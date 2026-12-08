"""Convert reviewed source channels with an explicit layout and coverage inventory."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from histoscale.annotation_conversion import convert_channels
from histoscale.io import atomic_json, sha256

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True, help="CSV with source_mask_path and coverage_path plus identity fields")
    parser.add_argument("--layout", required=True, help="Reviewed JSON channel layout; no inferred defaults")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Choose a new conversion directory")
    with open(args.layout, encoding="utf-8") as stream:
        layout = json.load(stream)
    frame = pd.read_csv(args.inventory)
    if not {"source_mask_path", "coverage_path", "image_path", "patient_id", "dataset", "slide_id", "split", "stain"}.issubset(frame):
        raise ValueError("Incomplete source inventory")
    output.mkdir(parents=True)
    rows = []
    for row in frame.to_dict("records"):
        with Image.open(row["source_mask_path"]) as image:
            mask = np.array(image)
        with Image.open(row["coverage_path"]) as image:
            coverage = np.array(image)
        with Image.open(row["image_path"]) as image:
            if image.size != (mask.shape[1], mask.shape[0]):
                raise ValueError("Image/annotation geometry mismatch")
        instances, types, valid = convert_channels(mask, coverage, layout)
        key = hashlib.sha256(str(row["source_mask_path"]).encode()).hexdigest()[:24]
        for field, array in (("instance_path", instances), ("type_path", types), ("valid_path", valid)):
            path = output/f"{key}_{field}.tiff"
            if path.exists():
                raise ValueError("Duplicate source mask in inventory")
            Image.fromarray(array).save(path)
            row[field] = path.as_posix()
        rows.append(row)
    pd.DataFrame(rows).to_csv(output/"manifest.csv", index=False)
    atomic_json(output/"conversion.json", {"layout": layout, "layout_sha256": sha256(args.layout),
                "inventory_sha256": sha256(args.inventory), "fields": len(rows)})
