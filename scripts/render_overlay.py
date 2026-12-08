import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from histoscale.reporting import overlay

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--alpha", type=float, default=.4)
    args = parser.parse_args()
    mask = np.load(args.mask, allow_pickle=False) if args.mask.endswith(".npy") else np.array(Image.open(args.mask))
    with Image.open(args.image) as image:
        result = overlay(np.array(image.convert("RGB")), mask, args.alpha)
    target = Path(args.output)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    result.save(target)
