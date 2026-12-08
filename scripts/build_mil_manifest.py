"""Join feature sidecars to curated slide labels, rejecting missing/extra matches."""
import argparse
import json
from pathlib import Path
import pandas as pd
from histoscale.io import sha256
from histoscale.manifest import validate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True, help="One curated row per dataset and slide_id")
    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    labels = pd.read_csv(args.labels)
    if labels.duplicated(["dataset", "slide_id"]).any():
        raise ValueError("Duplicate slide label records")
    records = []
    fingerprints = set()
    for path in sorted(Path(args.features).glob("*.json")):
        with path.open(encoding="utf-8") as stream:
            source = json.load(stream)
        target = path.with_suffix(".npy")
        if not target.is_file() or sha256(target) != source["embedding_sha256"]:
            raise ValueError(f"Feature checksum mismatch: {target}")
        fingerprints.add((source["encoder"], source["revision"], source["transform"], source["shape"][1]))
        records.append({"dataset": source["dataset"], "slide_id": source["slide_id"],
                        "embedding_path": target.as_posix(), "embedding_sha256": source["embedding_sha256"]})
    if len(fingerprints) != 1:
        raise ValueError("Use one encoder revision and preprocessing contract per feature cohort")
    features = pd.DataFrame(records)
    merged = labels.merge(features, on=["dataset", "slide_id"], how="outer", validate="one_to_one", indicator=True)
    if not (merged._merge == "both").all():
        raise ValueError("Slide-label and feature inventories do not match exactly")
    merged = validate(merged.drop(columns="_merge"), check_files=True)
    target = Path(args.output)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(target, index=False)
