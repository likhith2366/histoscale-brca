"""Explicit channel-map conversion for reviewed nuclei annotation releases."""
import numpy as np


def convert_channels(mask, validity, layout):
    """layout specifies semantic channel, weighted instance channels, and type IDs.

    No channel convention is assumed. Validity must be supplied independently from
    the reviewed annotation coverage; zero-valued source pixels are not assumed
    to be annotated negative tissue.
    """
    mask, validity = np.asarray(mask), np.asarray(validity)
    if mask.ndim != 3 or validity.shape != mask.shape[:2]:
        raise ValueError("Expected multi-channel mask and matching 2D validity image")
    semantic = mask[:, :, int(layout["semantic_channel"])].astype(np.int64)
    instances = np.zeros(mask.shape[:2], dtype=np.int64)
    for channel in layout["instance_channels"]:
        instances += mask[:, :, int(channel["index"])].astype(np.int64)*int(channel["multiplier"])
    if instances.min() < 0 or instances.max() > np.iinfo(np.int32).max:
        raise ValueError("Instance encoding exceeds supported nonnegative int32 IDs")
    mapping = {int(k): int(v) for k, v in layout["type_map"].items()}
    if any(value < 0 or value >= 255 for value in mapping.values()):
        raise ValueError("Mapped nucleus types must be 0..254")
    types = np.full(semantic.shape, 255, dtype=np.uint8)
    for source, target in mapping.items():
        types[(semantic == source) & (instances > 0)] = target
    valid = validity > 0
    ignored = np.isin(semantic, layout.get("ignore_semantic_codes", []))
    valid &= ~ignored
    # If a foreground object touches unknown coverage, exclude its entire extent.
    invalid_ids = np.unique(instances[~valid]); invalid_ids = invalid_ids[invalid_ids != 0]
    valid[np.isin(instances, invalid_ids)] = False
    types[~valid] = 255
    return instances.astype(np.int32), types, valid.astype(np.uint8)*255
