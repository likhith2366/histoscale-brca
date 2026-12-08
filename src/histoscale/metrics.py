"""Explicit class conventions and patient-clustered uncertainty."""
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score


def confusion_pixels(prediction, truth, classes, ignore_index=0):
    prediction, truth = np.asarray(prediction), np.asarray(truth)
    valid = truth != ignore_index
    if prediction.shape != truth.shape:
        raise ValueError("Prediction and truth shapes differ")
    if np.any((truth[valid] < 0) | (truth[valid] >= classes)) or np.any((prediction[valid] < 0) | (prediction[valid] >= classes)):
        raise ValueError("Unknown class ID")
    return np.bincount(classes*truth[valid].astype(int) + prediction[valid].astype(int), minlength=classes**2).reshape(classes, classes)


def tissue_scores(matrix, ignore_index=0):
    matrix = np.asarray(matrix, dtype=float)
    tp = matrix.diagonal()
    union = matrix.sum(0) + matrix.sum(1) - tp
    denominator = matrix.sum(0) + matrix.sum(1)
    keep = (np.arange(len(tp)) != ignore_index) & (union > 0)
    dice = np.divide(2*tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    return {"macro_dice": float(dice[keep].mean()) if keep.any() else None,
            "miou": float(iou[keep].mean()) if keep.any() else None,
            "per_class_dice": [float(dice[i]) if keep[i] else None for i in range(len(tp))],
            "per_class_iou": [float(iou[i]) if keep[i] else None for i in range(len(tp))],
            "confusion_matrix": matrix.astype(int).tolist()}


def classification_scores(labels, probabilities, ordinal=False):
    from .aggregation import validate_probabilities
    labels, probabilities = np.asarray(labels), validate_probabilities(probabilities)
    if len(labels) != len(probabilities) or not np.issubdtype(labels.dtype, np.integer) or (labels < 0).any() or (labels >= probabilities.shape[1]).any():
        raise ValueError("Labels must be valid integer classes aligned with probabilities")
    prediction, classes = probabilities.argmax(1), probabilities.shape[1]
    result = {"accuracy": float(np.mean(labels == prediction)),
              "macro_f1": float(f1_score(labels, prediction, labels=list(range(classes)), average="macro", zero_division=0)),
              "confusion_matrix": confusion_matrix(labels, prediction, labels=list(range(classes))).tolist()}
    try:
        result["auroc"] = float(roc_auc_score(labels, probabilities[:, 1]) if classes == 2 else
                                roc_auc_score(labels, probabilities, multi_class="ovr", labels=list(range(classes))))
    except ValueError:
        result["auroc"] = None
    if result["auroc"] is not None and not np.isfinite(result["auroc"]):
        result["auroc"] = None
    if ordinal:
        kappa = cohen_kappa_score(labels, prediction, labels=list(range(classes)), weights="quadratic")
        result.update(exact_agreement=result["accuracy"], quadratic_weighted_kappa=float(kappa) if np.isfinite(kappa) else None)
    return result


def panoptic_quality(truth, prediction, threshold=0.5):
    if not 0.5 <= threshold < 1:
        raise ValueError("Unique matching protocol requires threshold >= 0.5, using strict >")
    truth_ids = np.unique(truth); truth_ids = truth_ids[truth_ids != 0]
    pred_ids = np.unique(prediction); pred_ids = pred_ids[pred_ids != 0]
    from .instance_metrics import instance_matches
    matches = [item[2] for item in instance_matches(truth, prediction, threshold)]
    tp = len(matches); fp = len(pred_ids)-tp; fn = len(truth_ids)-tp
    denominator = tp + 0.5*fp + 0.5*fn
    return {"pq": sum(matches)/denominator if denominator else None,
            "detection_f1": tp/denominator if denominator else None,
            "tp": tp, "fp": fp, "fn": fn, "count_absolute_error": abs(len(truth_ids)-len(pred_ids))}


def clustered_bootstrap(frame, statistic, group="patient_id", repeats=1000, seed=42):
    if frame.empty or repeats < 2:
        raise ValueError("Nonempty cohort and >=2 replicates required")
    import pandas as pd
    groups = list(frame.groupby(group))
    rng = np.random.default_rng(seed)
    scores = [statistic(pd.concat([groups[i][1] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(repeats)]
    scores = np.asarray([score for score in scores if score is not None and np.isfinite(score)])
    if len(scores) < 2:
        raise ValueError("Not enough valid bootstrap statistics")
    return {"estimate": float(statistic(frame)), "lower_95": float(np.quantile(scores, .025)),
            "upper_95": float(np.quantile(scores, .975)), "valid_replicates": len(scores)}
