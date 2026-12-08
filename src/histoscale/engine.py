"""Single-process and DDP training. No work runs at import time."""
import time
import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from .checkpoint import restore, save
from .datasets import Bags, Patches
from .distributed import cleanup, reduce_totals, setup
from .io import atomic_json, provenance, sha256
from .losses import ordinal_loss, segmentation_loss, nuclei_loss
from .manifest import read_manifest
from .models import make_model
from . import random_state


def build_dataset(frame, config, training=False):
    task = config["task"]
    if task == "mil":
        return Bags(frame, config.get("max_tiles", 4096), training)
    if task == "nuclei":
        from .nuclei_dataset import NucleiPatches
        return NucleiPatches(frame, config.get("size", 256), training)
    return Patches(frame, task, config.get("size", 256), training and config.get("augment", True),
                   config["model"]["classes"], config)


def objective(output, target, config, device):
    if config["task"] == "segmentation":
        weights = config.get("class_weights")
        weights = torch.tensor(weights, device=device, dtype=output.dtype) if weights else None
        return segmentation_loss(output, target, config.get("ignore_index", 0), weights)
    if config["task"] == "her2":
        return ordinal_loss(output, target)
    if config["task"] == "nuclei":
        return nuclei_loss(output, target)
    return nn.functional.cross_entropy(output, target)


def to_device(target, device):
    return {k: to_device(v, device) for k, v in target.items()} if isinstance(target, dict) else target.to(device)


def forward(model, inputs):
    if isinstance(inputs, dict):
        return model(**inputs) if "context" in inputs or "embedding" in inputs else model(inputs["image"])
    return model(inputs)


def batch_count(inputs):
    return len(inputs["image"]) if isinstance(inputs, dict) else len(inputs)


def train(config, resume=None):
    from .configuration import validate_config
    validate_config(config)
    reference = config.get("preprocessing", {}).get("stain_reference")
    if reference:
        with open(reference, encoding="utf-8") as stream:
            config["preprocessing"]["stain_reference_values"] = json.load(stream)
        config["preprocessing"]["stain_reference_sha256"] = sha256(reference)
    device, rank, world = setup(config.get("seed", 42))
    try:
        _train(config, resume, device, rank, world)
    finally:
        cleanup()


def _train(config, resume, device, rank, world):
    output_dir = Path(config["output_dir"])
    if not resume and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Choose an empty output_dir or explicitly resume a checkpoint")
    frame = read_manifest(config["manifest"])
    reference = config.get("preprocessing", {}).get("stain_reference_values")
    if reference and reference.get("manifest_sha256") != sha256(config["manifest"]):
        raise ValueError("Stain reference must be fitted against this exact frozen training manifest")
    train_frame, val_frame = frame[frame.split == "train"], frame[frame.split == "val"]
    if train_frame.empty or val_frame.empty:
        raise ValueError("Both train and validation cohorts are required")
    training = build_dataset(train_frame, config, True)
    validation = build_dataset(val_frame, config)
    batch = config.get("batch_size", 8)
    if config["task"] == "mil" and batch != 1:
        raise ValueError("Variable-size bags require batch_size=1")
    if len(training) < world*batch:
        raise ValueError("Training cohort too small for configured distributed batch")
    sampler = DistributedSampler(training, shuffle=True, seed=config.get("seed", 42), drop_last=True) if world > 1 else None
    loader = DataLoader(training, batch_size=batch, shuffle=sampler is None, sampler=sampler,
                        num_workers=config.get("workers", 0), pin_memory=device.type == "cuda", drop_last=True)
    # Unequal validation shards are intentional: no duplicated evaluation samples.
    val_loader = DataLoader(Subset(validation, list(range(rank, len(validation), world))),
                            batch_size=batch, num_workers=config.get("workers", 0))
    model = make_model(config).to(device)
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                        find_unused_parameters=config["task"] == "mil" or not config.get("model", {}).get("attention", True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("lr", 0.0001), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    start, best = 0, float("inf")
    if resume:
        state = restore(resume, model, optimizer, scheduler)
        if state["config"] != config:
            raise ValueError("Resume config differs; start a new experiment for configuration changes")
        if state.get("manifest_sha256") != sha256(config["manifest"]):
            raise ValueError("Training manifest changed since checkpoint creation")
        start, best = state["epoch"]+1, state["best_loss"]
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata = provenance(config, config["manifest"])
        metadata.update(world_size=world, effective_batch=batch*world, torch=str(torch.__version__),
                        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                        parameters=sum(p.numel() for p in model.parameters()))
        atomic_json(output_dir / "provenance.json", metadata)
    amp = config.get("amp", "none") == "bf16" and device.type == "cuda"
    if amp and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 requested on unsupported GPU")
    if resume:
        if state.get("rng_states") is None:
            raise ValueError("Checkpoint lacks per-rank RNG state; use it as weights for a new run")
        random_state.restore(state["rng_states"], rank, world)
    for epoch in range(start, config["epochs"]):
        if sampler is not None:
            sampler.set_epoch(epoch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        began = time.perf_counter()
        model.train()
        loss_sum, samples = 0., 0
        for images, target in loader:
            images, target = to_device(images, device), to_device(target, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = objective(forward(model, images), target, config, device)
            finite, = reduce_totals([int(torch.isfinite(loss))], device)
            if finite != world:
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            loss_sum += float(loss.detach())*batch_count(images)
            samples += batch_count(images)
        scheduler.step()
        # Bypass DDP wrapper for uneven validation shard lengths.
        module = model.module if hasattr(model, "module") else model
        module.eval()
        val_sum, val_count = 0., 0
        with torch.inference_mode():
            for images, target in val_loader:
                images, target = to_device(images, device), to_device(target, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    loss = objective(forward(module, images), target, config, device)
                val_sum += float(loss)*batch_count(images)
                val_count += batch_count(images)
        loss_sum, samples, val_sum, val_count = reduce_totals([loss_sum, samples, val_sum, val_count], device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter()-began
        val_loss = val_sum / val_count
        if not math.isfinite(val_loss) or not math.isfinite(loss_sum):
            raise FloatingPointError("Nonfinite epoch summary; checkpoint not written")
        improved = val_loss < best
        best = min(best, val_loss)
        rng_states = random_state.gather()
        if rank == 0:
            atomic_json(output_dir / f"epoch_{epoch:04d}.json",
                        {"epoch": epoch, "train_loss": loss_sum/samples, "val_loss": val_loss,
                         "seconds_train_and_validation": seconds, "training_samples": int(samples),
                         "gpu_hours": seconds*world/3600 if device.type == "cuda" else 0})
            save(output_dir/"last.pt", model, optimizer, scheduler, epoch, config, best, rng_states)
            if improved:
                save(output_dir/"best.pt", model, optimizer, scheduler, epoch, config, best, rng_states)
