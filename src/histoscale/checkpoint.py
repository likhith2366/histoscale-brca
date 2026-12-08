"""Local checkpoints. Load only files from trusted experiment runs."""
import os
from pathlib import Path
import torch
from .io import sha256


def save(path, model, optimizer, scheduler, epoch, config, best_loss, rng_states=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    module = model.module if hasattr(model, "module") else model
    state = {"model": module.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "epoch": epoch, "config": config,
             "best_loss": best_loss, "manifest_sha256": sha256(config["manifest"]),
             "rng_states": rng_states}
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def restore(path, model, optimizer=None, scheduler=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    module = model.module if hasattr(model, "module") else model
    module.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    return state
