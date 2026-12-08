"""Macenko experiment for H&E only; fit a training reference before transforming."""
import numpy as np


def estimate(rgb, alpha=1, beta=0.15):
    od = -np.log((np.asarray(rgb, dtype=float).reshape(-1, 3) + 1) / 256)
    tissue = od[(od > beta).all(axis=1)]
    if len(tissue) < 50:
        raise ValueError("Insufficient tissue for stain estimation")
    _, vectors = np.linalg.eigh(np.cov(tissue, rowvar=False))
    basis = vectors[:, -2:]
    projected = tissue @ basis
    phi = np.arctan2(projected[:, 1], projected[:, 0])
    low, high = np.percentile(phi, [alpha, 100-alpha])
    stains = basis @ np.array([[np.cos(low), np.cos(high)], [np.sin(low), np.sin(high)]])
    stains = np.abs(stains)
    stains = stains[:, np.argsort(-stains[0])]
    if np.linalg.cond(stains) > 100:
        raise ValueError("Unstable stain basis")
    concentrations = np.maximum(np.linalg.lstsq(stains, od.T, rcond=None)[0], 0)
    scale = np.maximum(np.percentile(concentrations, 99, axis=1), 1e-6)
    return stains, scale


def normalize(rgb, reference_stains, reference_scale, stain="HE"):
    if stain != "HE":
        raise ValueError("H&E normalization is forbidden on HER2 IHC")
    source, scale = estimate(rgb)
    od = -np.log((np.asarray(rgb, dtype=float).reshape(-1, 3) + 1) / 256)
    concentration = np.maximum(np.linalg.lstsq(source, od.T, rcond=None)[0], 0)
    concentration *= (np.asarray(reference_scale) / scale)[:, None]
    output = 256 * np.exp(-np.asarray(reference_stains) @ concentration) - 1
    return np.clip(output.T.reshape(np.asarray(rgb).shape), 0, 255).astype(np.uint8)
