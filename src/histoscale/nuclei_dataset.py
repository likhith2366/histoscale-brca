import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .nuclei import distance_targets


class NucleiPatches(Dataset):
    """Expects converted instance/type/valid masks; never treats unlabeled tissue as negative."""
    def __init__(self, frame, size=256, augment=False):
        self.frame, self.size, self.augment = frame.reset_index(drop=True), size, augment
        if not (frame.stain == "HE").all():
            raise ValueError("Nuclei training requires H&E")
        required = {"instance_path", "type_path", "valid_path"}
        if not required.issubset(frame):
            raise ValueError(f"Nuclei data needs converted masks: {required}")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            rgb = np.array(image.convert("RGB").resize((self.size, self.size)))
        arrays = []
        for field in ("instance_path", "type_path", "valid_path"):
            with Image.open(row[field]) as image:
                arrays.append(np.array(image.resize((self.size, self.size), Image.Resampling.NEAREST), dtype=np.int32))
        instances, types, valid = arrays
        if any(a.ndim != 2 for a in arrays):
            raise ValueError("Nuclei masks must be single-channel")
        types = np.where((instances > 0) & (types != 255), types, -1)
        if self.augment and torch.rand(()) < .5:
            rgb, instances, types, valid = [np.flip(a, 1).copy() for a in (rgb, instances, types, valid)]
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()/255, {
            "foreground": torch.from_numpy((instances > 0).copy()),
            "distance": torch.from_numpy(distance_targets(instances)),
            "types": torch.from_numpy(types.copy()).long(), "valid": torch.from_numpy((valid > 0).copy())}
