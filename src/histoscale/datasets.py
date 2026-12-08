"""Manifest-backed supervised patches and cached slide bags."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class Patches(Dataset):
    def __init__(self, frame, task, size=256, augment=False, classes=22):
        self.frame = frame.reset_index(drop=True)
        self.task, self.size, self.augment, self.classes = task, size, augment, classes
        stain = "HER2_IHC" if task == "her2" else "HE"
        if not (frame.stain == stain).all():
            raise ValueError(f"{task} requires {stain} only")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            rgb = np.array(image.convert("RGB").resize((self.size, self.size)))
        if self.task == "segmentation":
            with Image.open(row.mask_path) as mask:
                target = np.array(mask.resize((self.size, self.size), Image.Resampling.NEAREST), dtype=np.int64)
            if target.ndim != 2 or target.min() < 0 or target.max() >= self.classes:
                raise ValueError("Mask must contain original integer class IDs")
        else:
            target = np.array(int(row.label), dtype=np.int64)
            if not 0 <= target < self.classes:
                raise ValueError("Class label outside configured range")
        if self.augment and torch.rand(()) < 0.5:
            rgb = np.flip(rgb, axis=1)
            if target.ndim == 2:
                target = np.flip(target, axis=1)
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255, torch.from_numpy(target.copy())


class Bags(Dataset):
    def __init__(self, frame, max_tiles=4096, training=False):
        self.frame, self.max_tiles, self.training = frame.reset_index(drop=True), max_tiles, training
        if not (frame.stain == "HE").all():
            raise ValueError("H&E MIL requires HE manifests")
        if frame.slide_id.duplicated().any():
            raise ValueError("MIL manifest must have one row per slide")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        features = torch.from_numpy(np.load(row.embedding_path, allow_pickle=False)).float()
        if features.ndim != 2 or len(features) == 0 or not torch.isfinite(features).all():
            raise ValueError("Expected finite nonempty [tiles, features] embedding array")
        if len(features) > self.max_tiles:
            indices = (torch.randperm(len(features))[:self.max_tiles] if self.training else
                       torch.linspace(0, len(features)-1, self.max_tiles).long())
            features = features[indices]
        return features, torch.tensor(int(row.label))
