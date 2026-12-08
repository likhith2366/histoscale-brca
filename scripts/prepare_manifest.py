"""Validate or assign a case-grouped split to a curated inventory; never invent labels."""
import argparse
from pathlib import Path
import pandas as pd
from histoscale.manifest import assign_splits, validate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--assign-splits", action="store_true", help="Only for sources without official partitions")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    target = Path(args.output)
    if target.exists():
        raise FileExistsError("Manifests are immutable; choose a new output name")
    frame = pd.read_csv(args.inventory)
    frame = assign_splits(frame, args.seed) if args.assign_splits else validate(frame, True)
    validate(frame, True)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
