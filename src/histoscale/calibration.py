"""Validation-only temperature scaling; confidence is not a clinical guarantee."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from .aggregation import validate_probabilities


def fit_temperature(logits, labels):
    logits, labels = np.asarray(logits, dtype=float), np.asarray(labels)
    if logits.ndim != 2 or not np.isfinite(logits).all() or len(logits) != len(labels) or len(labels) < 2:
        raise ValueError("Need finite aligned validation logits and labels")
    if not np.issubdtype(labels.dtype, np.integer) or (labels < 0).any() or (labels >= logits.shape[1]).any():
        raise ValueError("Invalid validation labels")
    def nll(log_temperature):
        scaled = logits / np.exp(log_temperature)
        return float(np.mean(logsumexp(scaled, axis=1)-scaled[np.arange(len(labels)), labels]))
    fit = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    if not fit.success:
        raise RuntimeError("Temperature fit did not converge")
    return {"temperature": float(np.exp(fit.x)), "validation_nll_before": nll(0),
            "validation_nll_after": float(fit.fun)}


def apply_temperature(logits, temperature):
    values = np.asarray(logits, dtype=float)
    if not np.isfinite(temperature) or temperature <= 0 or not np.isfinite(values).all():
        raise ValueError("Invalid logits or temperature")
    return softmax(values/temperature, axis=-1)


def calibration_scores(labels, probabilities, bins=10):
    values = validate_probabilities(probabilities)
    labels = np.asarray(labels, dtype=int)
    if len(labels) != len(values) or (labels < 0).any() or (labels >= values.shape[1]).any() or bins < 1:
        raise ValueError("Invalid labels or bin count")
    confidence, correct = values.max(1), values.argmax(1) == labels
    assignments = np.minimum((confidence*bins).astype(int), bins-1)
    reliability, ece = [], 0.
    for index in range(bins):
        mask = assignments == index
        if not mask.any():
            continue
        accuracy, mean = float(correct[mask].mean()), float(confidence[mask].mean())
        ece += abs(accuracy-mean)*float(mask.mean())
        reliability.append({"lower": index/bins, "upper": (index+1)/bins,
                            "count": int(mask.sum()), "accuracy": accuracy, "confidence": mean})
    truth = np.eye(values.shape[1])[labels]
    return {"ece": ece, "multiclass_brier": float(np.mean(np.sum((values-truth)**2, axis=1))),
            "nll": float(-np.log(np.maximum(values[np.arange(len(labels)), labels], 1e-12)).mean()),
            "reliability_bins": reliability}
