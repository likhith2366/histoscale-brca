"""Disk-backed overlap blending and explicit uncovered-pixel masks."""
from pathlib import Path
import numpy as np


class ProbabilityStitcher:
    def __init__(self, directory, width, height, classes):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.total = np.lib.format.open_memmap(directory/"probability_sum.npy", mode="w+", dtype="float32", shape=(classes, height, width))
        self.weight = np.lib.format.open_memmap(directory/"coverage_weight.npy", mode="w+", dtype="float32", shape=(height, width))
        self.total[:] = 0; self.weight[:] = 0

    def add(self, x, y, probability):
        _, height, width = probability.shape
        window = np.maximum(np.outer(np.hanning(height), np.hanning(width)), 0.01).astype(np.float32)
        self.total[:, y:y+height, x:x+width] += probability * window
        self.weight[y:y+height, x:x+width] += window

    def finish(self, path, strip_height=256):
        height, width = self.weight.shape
        mask = np.lib.format.open_memmap(path, mode="w+", dtype="uint8", shape=(height, width))
        for y in range(0, height, strip_height):
            weights = self.weight[y:y+strip_height]
            probabilities = self.total[:, y:y+strip_height] / np.maximum(weights, 1e-8)
            mask[y:y+strip_height] = np.where(weights > 0, probabilities.argmax(0), 255)
        mask.flush(); self.total.flush(); self.weight.flush()
        return mask
