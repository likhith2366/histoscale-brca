"""Trainable baselines for separate pathology tasks."""
import torch
from torch import nn
from torch.nn import functional as F


def block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                         nn.GroupNorm(8, out_channels), nn.GELU(),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1),
                         nn.GroupNorm(8, out_channels), nn.GELU())


class AttentionGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.skip = nn.Conv2d(channels, channels//2, 1)
        self.gate = nn.Conv2d(channels, channels//2, 1)
        self.score = nn.Conv2d(channels//2, 1, 1)

    def forward(self, skip, gate):
        return skip * torch.sigmoid(self.score(F.gelu(self.skip(skip) + self.gate(gate))))


class AttentionUNet(nn.Module):
    """Four-scale decoder with optional downsampled context and tile-vector conditioning.

    Internal context is a downsampled view of the SAME field, not a wider WSI region.
    Supply a registered larger-field context crop for true physical multi-scale context.
    """
    def __init__(self, classes=22, base=32, context=True, embedding_dim=0, attention=True):
        super().__init__()
        widths = [base * 2**i for i in range(5)]
        self.encoders = nn.ModuleList([block(3 if i == 0 else widths[i-1], w)
                                       for i, w in enumerate(widths)])
        self.up = nn.ModuleList([nn.Conv2d(widths[i+1], widths[i], 1) for i in range(3, -1, -1)])
        self.gates = nn.ModuleList([AttentionGate(widths[i]) for i in range(3, -1, -1)])
        self.decoders = nn.ModuleList([block(2*widths[i], widths[i]) for i in range(3, -1, -1)])
        self.context = block(3, widths[-1]) if context else None
        self.context_gate = nn.Conv2d(2*widths[-1], widths[-1], 1) if context else None
        self.project = nn.Linear(embedding_dim, widths[-1]) if embedding_dim else None
        self.head = nn.Conv2d(base, classes, 1)
        self.attention = attention

    def forward(self, image, context=None, embedding=None):
        features, value = [], image
        for i, encoder in enumerate(self.encoders):
            value = encoder(F.max_pool2d(value, 2) if i else value)
            features.append(value)
        if self.context is not None:
            context = F.interpolate(image if context is None else context,
                                    size=value.shape[-2:], mode="bilinear", align_corners=False)
            context = self.context(context)
            gate = torch.sigmoid(self.context_gate(torch.cat([value, context], dim=1)))
            value = value + gate * context
        if self.project is not None:
            if embedding is None:
                raise ValueError("Configured foundation conditioning requires embeddings")
            value = value + self.project(embedding)[:, :, None, None]
        for up, gate, decode, skip in zip(self.up, self.gates, self.decoders, reversed(features[:-1])):
            value = up(F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False))
            value = decode(torch.cat([value, gate(skip, value) if self.attention else skip], dim=1))
        return self.head(value)


class NucleiNet(nn.Module):
    """Foreground, distance, and type heads; watershed gives instance IDs."""
    def __init__(self, types=4, base=32):
        super().__init__()
        self.backbone = AttentionUNet(classes=base, base=base)
        self.foreground = nn.Conv2d(base, 1, 1)
        self.distance = nn.Conv2d(base, 1, 1)
        self.types = nn.Conv2d(base, types, 1)

    def forward(self, image):
        features = self.backbone(image)
        return {"foreground": self.foreground(features),
                "distance": torch.sigmoid(self.distance(features)), "types": self.types(features)}


class AttentionMIL(nn.Module):
    def __init__(self, embedding_dim=1024, hidden=256, classes=2, pooling="attention"):
        super().__init__()
        if pooling not in {"attention", "mean"}:
            raise ValueError("Unsupported pooling")
        self.projection = nn.Sequential(nn.Linear(embedding_dim, hidden), nn.ReLU(), nn.Dropout(0.1))
        self.a, self.b, self.score = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)
        self.head, self.pooling = nn.Linear(hidden, classes), pooling

    def forward(self, bag, return_attention=False):
        values = self.projection(bag)
        weights = (torch.softmax(self.score(torch.tanh(self.a(values)) * torch.sigmoid(self.b(values))), dim=-2)
                   if self.pooling == "attention" else torch.ones_like(values[..., :1]) / values.shape[-2])
        logits = self.head((weights * values).sum(dim=-2))
        return (logits, weights.squeeze(-1)) if return_attention else logits


class HER2Classifier(nn.Module):
    """Small CNN baseline with categorical logits and ordinal training penalty."""
    def __init__(self, classes=4):
        super().__init__()
        self.network = nn.Sequential(block(3, 32), nn.MaxPool2d(2), block(32, 64),
                                     nn.MaxPool2d(2), block(64, 128), nn.AdaptiveAvgPool2d(1),
                                     nn.Flatten(), nn.Linear(128, classes))

    def forward(self, image):
        return self.network(image)


def make_model(config):
    task = config["task"]
    args = config.get("model", {})
    if task == "segmentation":
        return AttentionUNet(**args)
    if task == "her2":
        return HER2Classifier(**args)
    if task == "mil":
        return AttentionMIL(**args)
    if task == "nuclei":
        return NucleiNet(**args)
    raise ValueError(f"Unknown task: {task}")
