import argparse
import json
from pathlib import Path
import numpy as np
import torch
from histoscale.io import atomic_json, sha256
from histoscale.models import make_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sidecar", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["task"] != "mil":
        raise ValueError("MIL checkpoint required")
    with open(args.sidecar, encoding="utf-8") as stream:
        metadata = json.load(stream)
    path = Path(args.sidecar).with_suffix(".npy")
    if sha256(path) != metadata["embedding_sha256"]:
        raise ValueError("Feature integrity mismatch")
    matrix = np.load(path, allow_pickle=False)
    if len(matrix) != len(metadata["tiles"]) or not len(matrix):
        raise ValueError("Invalid feature/coordinate inventory")
    indices = torch.arange(len(matrix))
    maximum = config.get("max_tiles", 4096)
    if len(indices) > maximum:
        indices = torch.linspace(0, len(matrix)-1, maximum).long()
    model = make_model(config).to(args.device).eval(); model.load_state_dict(state["model"])
    with torch.inference_mode():
        logits, attention = model(torch.from_numpy(matrix[indices.numpy()]).float()[None].to(args.device), return_attention=True)
    rows = [{"tile_index": int(index), "image_path": metadata["tiles"][int(index)], "attention": float(weight)}
            for index, weight in zip(indices, attention[0].cpu())]
    atomic_json(args.output, {"slide_id": metadata["slide_id"], "tiles": rows,
                "probabilities": logits.softmax(-1)[0].cpu().tolist(), "checkpoint_sha256": sha256(args.checkpoint),
                "feature_sha256": metadata["embedding_sha256"], "interpretation": "aggregation weights, not causal explanations"})
