"""Tile paired semantic ROI images without destroying nuclei-scale resolution."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from histoscale.io import atomic_json, sha256
from histoscale.manifest import read_manifest
from histoscale.tiling import coordinates


def main(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Choose a new tile destination")
    frame = read_manifest(args.manifest)
    if "mask_path" not in frame or not (frame.stain == "HE").all():
        raise ValueError("Paired H&E semantic ROI manifest required")
    if args.context_factor and args.context_factor <= 1:
        raise ValueError("Context factor must be 0 or >1")
    output.mkdir(parents=True)
    rows = []
    for row in frame.to_dict("records"):
        with Image.open(row["image_path"]) as source, Image.open(row["mask_path"]) as annotations:
            source = source.convert("RGB")
            if source.size != annotations.size:
                raise ValueError("Paired image/mask geometry mismatch")
            key = hashlib.sha256(row["image_path"].encode()).hexdigest()[:20]
            folder = output/key; folder.mkdir()
            for x, y, w, h in coordinates(*source.size, args.size, args.overlap):
                mask = np.array(annotations.crop((x, y, x+w, y+h)))
                if mask.ndim != 2:
                    raise ValueError("Semantic masks must be single-channel class IDs")
                if float((mask != 0).mean()) < args.min_annotated_fraction:
                    continue
                image = Image.new("RGB", (args.size, args.size), "white")
                image.paste(source.crop((x, y, x+w, y+h)))
                target = np.zeros((args.size, args.size), dtype=mask.dtype)
                target[:h, :w] = mask
                image_path, mask_path = folder/f"{x}_{y}.png", folder/f"{x}_{y}_mask.png"
                image.save(image_path); Image.fromarray(target).save(mask_path)
                record = {**row, "image_path": image_path.as_posix(), "mask_path": mask_path.as_posix(),
                          "source_roi_path": row["image_path"], "roi_x": x, "roi_y": y,
                          "width": args.size, "height": args.size, "sha256": sha256(image_path),
                          "mask_sha256": sha256(mask_path)}
                if args.context_factor:
                    wide = round(args.size*args.context_factor)
                    left, top = x+(args.size-wide)//2, y+(args.size-wide)//2
                    # Require complete context within this ROI; never invent adjacent tissue.
                    if left < 0 or top < 0 or left+wide > source.width or top+wide > source.height:
                        continue
                    context = source.crop((left, top, left+wide, top+wide)).resize((args.size, args.size), Image.Resampling.BILINEAR)
                    context_path = folder/f"{x}_{y}_context.png"; context.save(context_path)
                    record.update(context_path=context_path.as_posix(), context_factor=args.context_factor)
                rows.append(record)
    if not rows:
        raise ValueError("No valid annotated tiles; review context and annotation thresholds")
    pd.DataFrame(rows).to_csv(output/"manifest.csv", index=False)
    atomic_json(output/"tiling.json", {"source_manifest_sha256": sha256(args.manifest),
                "size": args.size, "overlap": args.overlap, "tiles": len(rows), "context_factor": args.context_factor})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--context-factor", type=float, default=0)
    parser.add_argument("--min-annotated-fraction", type=float, default=.1)
    main(parser.parse_args())
