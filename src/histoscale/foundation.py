"""Explicitly requested gated model access; no model download at import time."""
import torch
from torch import nn


def load_encoder(name, revision, device="cpu"):
    import timm
    from timm.data import create_transform, resolve_data_config
    if not revision:
        raise ValueError("Pin the upstream checkpoint revision for reproducibility")
    if name == "uni":
        model = timm.create_model(f"hf-hub:MahmoodLab/UNI@{revision}", pretrained=True,
                                  init_values=1e-5, dynamic_img_size=True)
    elif name == "virchow":
        from timm.layers import SwiGLUPacked
        model = timm.create_model(f"hf-hub:paige-ai/Virchow@{revision}", pretrained=True,
                                  mlp_layer=SwiGLUPacked, act_layer=nn.SiLU)
    else:
        raise ValueError("Choose uni or virchow")
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model), is_training=False)
    return model.to(device).eval(), transform


@torch.inference_mode()
def encode(model, images, name):
    features = model(images)
    if name == "virchow":
        if features.ndim != 3:
            raise ValueError("Virchow must return class and patch tokens")
        return torch.cat([features[:, 0], features[:, 1:].mean(dim=1)], dim=-1)
    if features.ndim != 2:
        raise ValueError("UNI must return a tile embedding")
    return features
