"""Run before training: inspect paired geometry, hashes, coverage and cohort sizes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from histoscale.io import atomic_json, sha256
from histoscale.manifest import validate


def audit(paths, check_hashes=False):
    frame = validate(pd.concat([pd.read_csv(path) for path in paths], ignore_index=True), check_files=True)
    errors = []
    for index, row in frame.iterrows():
        try:
            with Image.open(row.image_path) as image:
                size = image.size
                image.verify()
            if check_hashes and "sha256" in frame and pd.notna(row.sha256) and sha256(row.image_path) != row.sha256:
                raise ValueError("Image checksum mismatch")
            for field in ("mask_path", "instance_path", "type_path", "valid_path"):
                if field not in frame or pd.isna(row[field]):
                    continue
                with Image.open(row[field]) as image:
                    if image.size != size:
                        raise ValueError(f"{field} geometry differs from image")
                    array = np.array(image)
                    if array.ndim != 2:
                        raise ValueError(f"{field} must be single-channel")
                    if field == "mask_path" and ((array < 0).any() or (array > 21).any()):
                        raise ValueError("BCSS mask ID outside original 0..21 taxonomy")
            for field in ("context_path", "tile_embedding_path", "embedding_path"):
                if field in frame and pd.notna(row[field]) and not Path(row[field]).is_file():
                    raise FileNotFoundError(row[field])
        except (OSError, ValueError) as error:
            errors.append({"row": int(index), "image_path": str(row.image_path), "error": str(error)})
    counts = frame.groupby(["dataset", "split"]).agg(rows=("image_path", "size"), patients=("case_id", "nunique"), slides=("slide_id", "nunique")).reset_index()
    return {"passed": not errors, "errors": errors, "cohorts": counts.to_dict("records"),
            "source_manifests": [{"path": path, "sha256": sha256(path)} for path in paths],
            "warning": "File integrity and grouping do not establish annotation correctness or clinical validity"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--check-hashes", action="store_true")
    args = parser.parse_args()
    result = audit(args.manifests, args.check_hashes)
    atomic_json(args.output, result)
    if not result["passed"]:
        raise SystemExit("Dataset audit failed; inspect the report")
