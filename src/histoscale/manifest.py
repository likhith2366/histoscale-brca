"""Canonical case identity, schema validation, and deterministic grouped splitting."""
import hashlib
import re
from pathlib import Path
import pandas as pd

REQUIRED = {"dataset", "patient_id", "slide_id", "image_path", "stain", "split"}


def canonical_case(dataset, patient):
    patient = str(patient).strip().upper()
    match = re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?![A-Z0-9])", patient)
    if match:
        return match.group(0)
    if not patient:
        raise ValueError("Missing patient identifier")
    return f"{dataset}:{patient}"


def validate(frame, check_files=False):
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")
    if frame.empty or frame[list(REQUIRED)].isna().any().any():
        raise ValueError("Empty manifest or missing mandatory values")
    if (frame[list(REQUIRED)].astype(str).apply(lambda s: s.str.strip().eq("")).any().any()):
        raise ValueError("Blank mandatory value")
    if not set(frame.stain).issubset({"HE", "HER2_IHC"}):
        raise ValueError("Stain must be HE or HER2_IHC")
    if not set(frame.split).issubset({"train", "val", "test"}):
        raise ValueError("Invalid split")
    keys = [canonical_case(d, p) for d, p in zip(frame.dataset, frame.patient_id)]
    audit = frame.assign(case_id=keys)
    if (audit.groupby("case_id").split.nunique() > 1).any():
        raise ValueError("Patient leakage across splits (including shared TCGA datasets)")
    if (audit.groupby(["dataset", "slide_id"]).case_id.nunique() > 1).any():
        raise ValueError("Slide maps to multiple patients")
    for column in ("image_path", "sha256"):
        if column in frame and (audit.groupby(column).split.nunique() > 1).any():
            raise ValueError(f"Duplicate {column} across splits")
    if check_files:
        for path in frame.image_path:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
    return audit


def assign_splits(frame, seed=42, train=0.7, val=0.15):
    if not 0 < train < 1 or not 0 < val < 1 or train + val >= 1:
        raise ValueError("Fractions must leave nonempty train, val, and test proportions")
    result = frame.copy()
    def split(row):
        key = canonical_case(row.dataset, row.patient_id)
        value = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:16], 16) / 2**64
        return "train" if value < train else "val" if value < train + val else "test"
    result["split"] = result.apply(split, axis=1)
    return validate(result)


def read_manifest(path, check_files=True):
    return validate(pd.read_csv(path, dtype={"patient_id": str, "slide_id": str}), check_files)
