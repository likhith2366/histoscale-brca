"""Fit one explicitly chosen training-only H&E normalization reference."""
import argparse
from pathlib import Path
from histoscale.io import atomic_json, sha256
from histoscale.manifest import read_manifest
from histoscale.preprocessing import read_rgb
from histoscale.stain import estimate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError("Reference artifacts are immutable")
    frame = read_manifest(args.manifest)
    rows = frame[frame.image_path.map(lambda p: Path(p).resolve() == Path(args.image).resolve())]
    if len(rows) != 1 or rows.iloc[0].split != "train" or rows.iloc[0].stain != "HE":
        raise ValueError("Select exactly one verified training H&E image")
    stains, scale = estimate(read_rgb(args.image))
    atomic_json(args.output, {"split": "train", "stain": "HE", "stains": stains.tolist(),
                "scale": scale.tolist(), "image_sha256": sha256(args.image),
                "manifest_sha256": sha256(args.manifest), "patient_id": rows.iloc[0].patient_id})
