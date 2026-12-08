"""Nuclei slide inference with overlap reconciliation and geometry export."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from histoscale.instance_merge import InstanceMerger
from histoscale.io import atomic_json, sha256
from histoscale.models import make_model
from histoscale.nuclei import separate
from histoscale.preprocessing import flatten_white
from histoscale.qc import quality
from histoscale.tiling import coordinates


def main(args):
    import openslide
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("Use a new slide output directory")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["config"]["task"] != "nuclei":
        raise ValueError("Expected nuclei checkpoint")
    model = make_model(state["config"]).to(args.device).eval()
    model.load_state_dict(state["model"])
    started = time.perf_counter(); accepted = rejected = 0
    with openslide.OpenSlide(args.slide) as slide:
        width, height = slide.level_dimensions[args.level]
        scale = slide.level_downsamples[args.level]
        merger = InstanceMerger(output, width, height, args.match_iou)
        with torch.inference_mode():
            for x, y, w, h in coordinates(width, height, args.tile_size, args.overlap):
                rgb = np.array(flatten_white(slide.read_region((round(x*scale), round(y*scale)), args.level, (w, h))))
                if not quality(rgb)["accepted"]:
                    rejected += 1
                    continue
                padded = np.pad(rgb, ((0, args.tile_size-h), (0, args.tile_size-w), (0, 0)), constant_values=255)
                image = torch.from_numpy(padded).permute(2, 0, 1).float()[None].to(args.device)/255
                result = model(image)
                foreground = result["foreground"].sigmoid()[0, 0, :h, :w].cpu().numpy()
                distance = result["distance"][0, 0, :h, :w].cpu().numpy()
                probabilities = result["types"].softmax(1)[0, :, :h, :w].cpu().numpy()
                instances = separate(foreground, distance, min_distance=args.min_distance)
                merger.add(x, y, instances, probabilities)
                accepted += 1
        records, audit = merger.finish()
        mpp_x, mpp_y = slide.properties.get("openslide.mpp-x"), slide.properties.get("openslide.mpp-y")
        covered_pixels = sum(int(np.count_nonzero(merger.coverage[y:y+256])) for y in range(0, height, 256))
        area = covered_pixels*float(mpp_x)*float(mpp_y)*scale**2/1e6 if mpp_x and mpp_y else None
        if area is not None and area <= 0:
            area = None
    atomic_json(output/"nuclei.json", {"instances": records, "audit": audit, "level": args.level,
                "downsample": scale, "coordinate_unit": "selected_level_pixels",
                "covered_field_area_mm2": area, "density_per_covered_mm2": len(records)/area if area else None,
                "accepted_tiles": accepted, "rejected_tiles": rejected, "seconds_end_to_end": time.perf_counter()-started,
                "checkpoint_sha256": sha256(args.checkpoint), "source_slide": args.slide})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slide", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--match-iou", type=float, default=.5)
    parser.add_argument("--min-distance", type=int, default=4)
    main(parser.parse_args())
