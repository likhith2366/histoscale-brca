"""Sparse instance matching and matched-object type metrics."""
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix


def instance_matches(truth, prediction, threshold=.5):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.shape != prediction.shape or truth.ndim != 2 or min(truth.min(), prediction.min()) < 0:
        raise ValueError("Aligned nonnegative 2D instance masks required")
    if not .5 <= threshold < 1:
        raise ValueError("Strict matching threshold must be >=0.5")
    tids, tc = np.unique(truth, return_counts=True)
    pids, pc = np.unique(prediction, return_counts=True)
    ta, pa = dict(zip(tids, tc)), dict(zip(pids, pc))
    pairs, intersections = np.unique(np.stack([truth.ravel(), prediction.ravel()], axis=1), axis=0, return_counts=True)
    matches = []
    for (tid, pid), intersection in zip(pairs, intersections):
        if tid == 0 or pid == 0:
            continue
        iou = intersection/(ta[tid]+pa[pid]-intersection)
        if iou > threshold:
            matches.append((int(tid), int(pid), float(iou)))
    return matches


def matched_types(truth, prediction, true_types, type_probabilities, classes):
    matches = instance_matches(truth, prediction)
    labels, predicted = [], []
    for tid, pid, _ in matches:
        values = true_types[truth == tid]
        values = values[(values >= 0) & (values < classes)]
        if not len(values):
            continue
        labels.append(int(np.bincount(values, minlength=classes).argmax()))
        predicted.append(int(type_probabilities[:, prediction == pid].mean(1).argmax()))
    return {"matched_typed_nuclei": len(labels), "true_types": labels, "predicted_types": predicted,
            "matched_type_macro_f1": float(f1_score(labels, predicted, labels=list(range(classes)), average="macro", zero_division=0)) if labels else None,
            "matched_type_confusion": confusion_matrix(labels, predicted, labels=list(range(classes))).tolist()}
