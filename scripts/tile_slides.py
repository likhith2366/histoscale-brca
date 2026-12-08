"""CPU-parallel WSI tiling with QC and output metadata, for execution later."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from histoscale.io import sha256
from histoscale.manifest import read_manifest
from histoscale.qc import quality
from histoscale.tiling import coordinates
from histoscale.slide import read_context
from histoscale.preprocessing import flatten_white


def tile_one(job):
    import openslide
    row, output, size, overlap, level, context_factor = job
    key = hashlib.sha256(f"{row['dataset']}:{row['slide_id']}".encode()).hexdigest()[:24]
    target = Path(output)/key
    target.mkdir(parents=True, exist_ok=False)
    records = []
    with openslide.OpenSlide(row["image_path"]) as slide:
        width, height = slide.level_dimensions[level]
        scale = slide.level_downsamples[level]
        for x, y, w, h in coordinates(width, height, size, overlap):
            image = flatten_white(slide.read_region((round(x*scale), round(y*scale)), level, (w, h)))
            qc = quality(np.array(image))
            if not qc["accepted"]:
                continue
            path = target/f"{x}_{y}.png"
            image.save(path)
            record = {**row, "image_path": path.as_posix(), "source_slide_path": row["image_path"],
                      "x": x, "y": y, "width": w, "height": h, "level": level,
                      "downsample": scale, "sha256": sha256(path), **qc}
            if context_factor:
                context_path = target/f"{x}_{y}_context.png"
                read_context(slide, x, y, w, h, level, context_factor, size).save(context_path)
                record.update(context_path=context_path.as_posix(), context_factor=context_factor,
                              context_sha256=sha256(context_path))
            for axis in ("x", "y"):
                mpp = slide.properties.get(f"openslide.mpp-{axis}")
                record[f"mpp_{axis}"] = float(mpp)*scale if mpp else None
            records.append(record)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--context-factor", type=float, default=0, help="0 disables; >1 adds registered context")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        raise ValueError("Invalid shard")
    if args.context_factor != 0 and args.context_factor <= 1:
        raise ValueError("Context factor must be 0 or >1")
    frame = read_manifest(args.manifest).sort_values(["dataset", "slide_id"])
    if frame.duplicated(["dataset", "slide_id"]).any():
        raise ValueError("Expected one source row per slide")
    jobs = [(row, args.output, args.size, args.overlap, args.level, args.context_factor)
            for row in frame.iloc[args.shard::args.shards].to_dict("records")]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(tile_one, jobs):
            rows.extend(result)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(args.output)/f"tiles_{args.shard:04d}.csv", index=False)
