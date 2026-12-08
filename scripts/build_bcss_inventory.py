"""Pair BCSS source ROIs without inventing split assignments."""
import argparse
import re
from pathlib import Path
import pandas as pd
from histoscale.io import sha256

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    masks = {}
    for path in Path(args.masks).rglob("*.png"):
        if path.name in masks:
            raise ValueError(f"Ambiguous mask filename: {path.name}")
        masks[path.name] = path
    rows = []
    for image in sorted(Path(args.images).rglob("*.png")):
        match = re.match(r"(?P<case>TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(?P<slide>[^_]+)_xmin(?P<x>\d+)_ymin(?P<y>\d+)_MPP-(?P<mpp>[\d.]+)\.png$", image.name)
        if not match or image.name not in masks:
            raise ValueError(f"Unrecognized or unpaired ROI: {image}")
        info = match.groupdict()
        rows.append({"dataset": "BCSS", "patient_id": info["case"],
                     "slide_id": info["case"]+"-"+info["slide"], "image_path": image.as_posix(),
                     "mask_path": masks[image.name].as_posix(), "stain": "HE",
                     "mpp_x": float(info["mpp"]), "mpp_y": float(info["mpp"]),
                     "source_x": int(info["x"]), "source_y": int(info["y"]), "sha256": sha256(image),
                     "mask_sha256": sha256(masks[image.name])})
    if not rows:
        raise ValueError("No paired ROIs found")
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
