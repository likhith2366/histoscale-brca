"""Evaluate full-resolution converted instance masks with resized model predictions."""
import argparse
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from histoscale.io import atomic_json, sha256
from histoscale.manifest import read_manifest
from histoscale.metrics import panoptic_quality
from histoscale.models import make_model
from histoscale.nuclei import separate
from histoscale.instance_metrics import matched_types


def main(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["task"] != "nuclei":
        raise ValueError("Expected nuclei checkpoint")
    model = make_model(config).to(args.device).eval()
    model.load_state_dict(state["model"])
    frame = read_manifest(args.manifest)
    frame = frame[frame.split == args.split]
    if frame.empty:
        raise ValueError("Empty cohort")
    records = []
    with torch.inference_mode():
        for row in frame.itertuples():
            with Image.open(row.instance_path) as image:
                truth = np.array(image, dtype=np.int32)
            with Image.open(row.valid_path) as image:
                valid = np.array(image) > 0
            if valid.shape != truth.shape:
                raise ValueError("Validity and instance masks have different geometry")
            # Partial annotations do not define all negatives needed for instance PQ.
            if not valid.all():
                raise ValueError("Instance PQ requires a fully annotated evaluation field; curate a complete ROI")
            with Image.open(row.image_path) as image:
                rgb = np.array(image.convert("RGB").resize((config["size"], config["size"])))
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float()[None].to(args.device)/255
            result = model(tensor)
            fg = F.interpolate(result["foreground"], size=truth.shape, mode="bilinear", align_corners=False).sigmoid()[0, 0].cpu().numpy()
            distance = F.interpolate(result["distance"], size=truth.shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            prediction = separate(fg, distance)
            with Image.open(row.type_path) as image:
                true_types = np.array(image, dtype=np.int32)
            if true_types.shape != truth.shape:
                raise ValueError("Type and instance masks have different geometry")
            type_probabilities = F.interpolate(result["types"], size=truth.shape, mode="bilinear", align_corners=False).softmax(1)[0].cpu().numpy()
            records.append({"patient_id": row.patient_id, "slide_id": row.slide_id,
                            **panoptic_quality(truth, prediction),
                            **matched_types(truth, prediction, true_types, type_probabilities, config["model"]["types"])})
    valid_pq = [r["pq"] for r in records if r["pq"] is not None]
    from sklearn.metrics import f1_score
    all_labels = [value for record in records for value in record["true_types"]]
    all_predictions = [value for record in records for value in record["predicted_types"]]
    type_f1 = float(f1_score(all_labels, all_predictions, labels=list(range(config["model"]["types"])), average="macro", zero_division=0)) if all_labels else None
    atomic_json(args.output, {"task": "nuclei", "unit": "annotated_field", "fields": records, "mean_field_pq": float(np.mean(valid_pq)) if valid_pq else None,
                "matched_type_macro_f1": type_f1, "typed_matched_count": len(all_labels),
                "count_mae": float(np.mean([r["count_absolute_error"] for r in records])),
                "checkpoint_sha256": sha256(args.checkpoint), "manifest_sha256": sha256(args.manifest),
                "matching": "strict IoU > 0.5", "split": args.split})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="cpu")
    main(parser.parse_args())
