import argparse
import json
import pandas as pd
from histoscale.aggregation import aggregate, uncertainty
from histoscale.calibration import calibration_scores
from histoscale.io import atomic_json, sha256
from histoscale.metrics import classification_scores, clustered_bootstrap

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--unit", choices=["patient_id", "specimen_id", "slide_id"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--review-threshold", type=float, default=.7)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    with open(args.evaluation, encoding="utf-8") as stream:
        source = json.load(stream)
    if source["task"] not in {"mil", "her2"}:
        raise ValueError("Classification predictions required")
    records = aggregate(source["predictions"], args.unit)
    probabilities, labels = [r["probabilities"] for r in records], [r["label"] for r in records]
    for record, flags in zip(records, uncertainty(probabilities, args.review_threshold, 2 if source["task"] == "her2" else None)):
        record.update(flags)
    frame = pd.DataFrame(records)
    interval = clustered_bootstrap(frame, lambda f: float((f.prediction == f.label).mean()),
                                   group="case_id", repeats=args.bootstrap)
    atomic_json(args.output, {"task": source["task"], "split": source["split"], "unit": args.unit,
                "predictions": records, "metrics": classification_scores(labels, probabilities, source["task"] == "her2"),
                "calibration": calibration_scores(labels, probabilities), "accuracy_ci": interval,
                "source_sha256": sha256(args.evaluation), "checkpoint_sha256": source["checkpoint_sha256"],
                "review_threshold": args.review_threshold, "aggregation": "mean_probability_research_baseline"})
