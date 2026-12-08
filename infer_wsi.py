"""Stream semantic WSI inference to disk; input and output use the selected pyramid level."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from histoscale.checkpoint import restore
from histoscale.io import atomic_json, sha256
from histoscale.models import make_model
from histoscale.qc import quality
from histoscale.stitching import ProbabilityStitcher
from histoscale.tiling import coordinates


def main(args):
    import openslide
    started = time.perf_counter()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["task"] != "segmentation":
        raise ValueError("This command produces semantic masks only")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty output directory to protect prior artifacts")
    model = make_model(config).to(args.device).eval()
    restore(args.checkpoint, model)
    accepted, rejected = 0, 0
    with openslide.OpenSlide(args.slide) as slide:
        if not 0 <= args.level < slide.level_count:
            raise ValueError("Invalid pyramid level")
        width, height = slide.level_dimensions[args.level]
        downsample = slide.level_downsamples[args.level]
        mpp = {axis: slide.properties.get(f"openslide.mpp-{axis}") for axis in ("x", "y")}
        stitcher = ProbabilityStitcher(output, width, height, config["model"]["classes"])
        with torch.inference_mode():
            for x, y, w, h in coordinates(width, height, args.tile_size, args.overlap):
                image = slide.read_region((round(x*downsample), round(y*downsample)), args.level, (w, h)).convert("RGB")
                rgb = np.array(image)
                if not quality(rgb)["accepted"]:
                    rejected += 1
                    continue
                padded = np.pad(rgb, ((0, args.tile_size-h), (0, args.tile_size-w), (0, 0)), constant_values=255)
                tensor = torch.from_numpy(padded).permute(2, 0, 1).float()[None].to(args.device)/255
                probability = model(tensor).softmax(1)[0, :, :h, :w].cpu().numpy()
                stitcher.add(x, y, probability)
                accepted += 1
        stitcher.finish(output/"semantic_mask.npy")
    atomic_json(output/"inference.json", {"slide": args.slide, "checkpoint_sha256": sha256(args.checkpoint),
                "level": args.level, "downsample": downsample, "base_mpp": mpp,
                "width": width, "height": height, "accepted_tiles": accepted, "rejected_tiles": rejected,
                "unknown_mask_value": 255, "seconds_end_to_end": time.perf_counter()-started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slide", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    main(parser.parse_args())
