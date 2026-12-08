"""Fit temperature on validation exports or apply it to disjoint test cases."""
import argparse
import json
from histoscale.calibration import apply_temperature, calibration_scores, fit_temperature
from histoscale.io import atomic_json, sha256
from histoscale.manifest import canonical_case


def case_ids(records):
    return sorted({canonical_case(r["dataset"], r["patient_id"]) for r in records})


def main(args):
    with open(args.evaluation, encoding="utf-8") as stream:
        evaluation = json.load(stream)
    records = evaluation["predictions"]
    if not records or any("logits" not in r for r in records):
        raise ValueError("Classification evaluation with raw logits required")
    logits, labels = [r["logits"] for r in records], [r["label"] for r in records]
    if args.fit:
        if evaluation["split"] != "val":
            raise ValueError("Calibration can only be fitted on validation predictions")
        result = fit_temperature(logits, labels)
        result.update(case_ids=case_ids(records), checkpoint_sha256=evaluation["checkpoint_sha256"],
                      task=evaluation["task"], source_sha256=sha256(args.evaluation), split="val",
                      unit=evaluation["unit"])
        atomic_json(args.output, result)
    else:
        with open(args.calibrator, encoding="utf-8") as stream:
            calibrator = json.load(stream)
        if evaluation["split"] != "test" or calibrator["split"] != "val":
            raise ValueError("Apply a validation calibrator only to test exports")
        if set(case_ids(records)) & set(calibrator["case_ids"]):
            raise ValueError("Calibration/test patient overlap")
        for key in ("checkpoint_sha256", "task", "unit"):
            if evaluation[key] != calibrator[key]:
                raise ValueError(f"Calibration contract mismatch: {key}")
        probabilities = apply_temperature(logits, calibrator["temperature"])
        for record, probability in zip(records, probabilities):
            record["probabilities"] = probability.tolist()
        from histoscale.metrics import classification_scores
        evaluation["metrics"] = classification_scores(labels, probabilities, evaluation["task"] == "her2")
        evaluation["calibration"] = calibration_scores(labels, probabilities)
        evaluation["calibrator_sha256"] = sha256(args.calibrator)
        atomic_json(args.output, evaluation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--fit", action="store_true")
    choice.add_argument("--calibrator")
    parser.add_argument("--output", required=True)
    main(parser.parse_args())
