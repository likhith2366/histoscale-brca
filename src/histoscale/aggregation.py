"""Explicit specimen/patient aggregation; never silently relabel patch metrics."""
import numpy as np
import pandas as pd
from .manifest import canonical_case


def validate_probabilities(probabilities):
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 2 or len(values) == 0 or values.shape[1] < 2:
        raise ValueError("Expected nonempty [samples, classes] probabilities")
    if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values.sum(1), 1, atol=1e-5):
        raise ValueError("Probabilities must be finite, nonnegative, and sum to one")
    return values


def aggregate(records, unit="patient_id"):
    if unit not in {"patient_id", "specimen_id", "slide_id"}:
        raise ValueError("Unsupported aggregation unit")
    frame = pd.DataFrame(records)
    required = {"dataset", "patient_id", "slide_id", "label", "probabilities", unit}
    if required - set(frame) or frame[list(required)].isna().any().any():
        raise ValueError("Missing verified identity/label fields")
    frame["case_id"] = [canonical_case(d, p) for d, p in zip(frame.dataset, frame.patient_id)]
    keys = ["case_id"] if unit == "patient_id" else ["case_id", "dataset", unit]
    output = []
    for _, rows in frame.groupby(keys, sort=True):
        if rows.label.nunique() != 1:
            raise ValueError("Conflicting labels within aggregation unit; define the target first")
        probability = validate_probabilities(rows.probabilities.tolist()).mean(0)
        first = rows.iloc[0]
        output.append({"dataset": str(first.dataset), "patient_id": str(first.patient_id),
                       "case_id": str(first.case_id), "unit": unit, "unit_id": str(first[unit]),
                       "label": int(first.label), "probabilities": probability.tolist(),
                       "source_rows": len(rows), "method": "arithmetic_mean_probability"})
    return output


def uncertainty(probabilities, threshold=0.7, equivocal_class=None):
    if not 0 < threshold <= 1:
        raise ValueError("Confidence threshold must be in (0,1]")
    values = validate_probabilities(probabilities)
    entropy = -(values*np.log(np.maximum(values, 1e-12))).sum(1)
    labels = values.argmax(1)
    return [{"prediction": int(label), "confidence": float(row.max()), "entropy": float(ent),
             "review_flag": bool(row.max() < threshold or label == equivocal_class)}
            for row, ent, label in zip(values, entropy, labels)]
