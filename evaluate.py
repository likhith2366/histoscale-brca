"""Evaluate one frozen checkpoint on an explicitly named held-out partition."""
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from histoscale.checkpoint import restore
from histoscale.engine import build_dataset, forward, to_device
from histoscale.io import atomic_json, sha256
from histoscale.manifest import read_manifest
from histoscale.metrics import classification_scores, confusion_pixels, tissue_scores
from histoscale.models import make_model


def main(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["task"] == "nuclei":
        raise ValueError("Use scripts/evaluate_nuclei.py for instance-level evaluation")
    frame = read_manifest(args.manifest)
    frame = frame[frame.split == args.split].reset_index(drop=True)
    if frame.empty:
        raise ValueError("Requested evaluation split is empty")
    model = make_model(config).to(args.device)
    restore(args.checkpoint, model)
    model.eval()
    loader = DataLoader(build_dataset(frame, config), batch_size=1, shuffle=False)
    classes = config["model"]["classes"]
    matrix = np.zeros((classes, classes), dtype=np.int64)
    labels, probabilities, predictions = [], [], []
    with torch.inference_mode():
        for i, (images, target) in enumerate(loader):
            output = forward(model, to_device(images, args.device))
            record = {"dataset": str(frame.iloc[i].dataset), "image_path": str(frame.iloc[i].image_path),
                      "patient_id": str(frame.iloc[i].patient_id), "slide_id": str(frame.iloc[i].slide_id)}
            if "specimen_id" in frame:
                record["specimen_id"] = str(frame.iloc[i].specimen_id)
            if config["task"] == "segmentation":
                cm = confusion_pixels(output.argmax(1).cpu().numpy(), target.numpy(), classes)
                matrix += cm
                record["confusion_matrix"] = cm.tolist()
            else:
                probability = output.softmax(-1)[0].cpu().numpy()
                labels.append(int(target[0])); probabilities.append(probability)
                record.update(label=labels[-1], probabilities=probability.tolist(), logits=output[0].cpu().tolist())
            predictions.append(record)
    metrics = tissue_scores(matrix) if config["task"] == "segmentation" else classification_scores(labels, probabilities, config["task"] == "her2")
    atomic_json(args.output, {"metrics": metrics, "predictions": predictions,
                            "checkpoint_sha256": sha256(args.checkpoint), "manifest_sha256": sha256(args.manifest),
                            "split": args.split, "task": config["task"], "unit": "manifest_row"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True)
    main(parser.parse_args())
