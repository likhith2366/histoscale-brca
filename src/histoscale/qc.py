"""Simple interpretable QC; thresholds require cohort validation."""
import numpy as np
from scipy.ndimage import laplace


def quality(rgb, min_tissue=0.15, min_focus=20.0):
    rgb = np.asarray(rgb, dtype=np.float32)
    gray = rgb.mean(axis=-1)
    saturation = rgb.max(axis=-1) - rgb.min(axis=-1)
    tissue = (gray < 235) & (saturation > 10)
    fraction = float(tissue.mean())
    focus = float(laplace(gray).var())
    return {"tissue_fraction": fraction, "focus_score": focus,
            "accepted": fraction >= min_tissue and focus >= min_focus}
