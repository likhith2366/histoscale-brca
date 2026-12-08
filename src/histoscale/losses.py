import torch
from torch.nn import functional as F


def segmentation_loss(logits, target, ignore_index=0, weights=None):
    valid = target != ignore_index
    if not valid.any():
        return logits.sum() * 0
    pixel_loss = F.cross_entropy(logits, target, ignore_index=ignore_index, weight=weights, reduction="none")
    denominator_ce = valid.sum() if weights is None else weights[target[valid]].sum()
    ce = pixel_loss.sum() / denominator_ce.clamp_min(1e-8)
    probability = logits.softmax(dim=1) * valid[:, None]
    truth = F.one_hot(target.masked_fill(~valid, 0), logits.shape[1]).permute(0, 3, 1, 2)
    truth = truth * valid[:, None]
    intersection = (probability * truth).sum((0, 2, 3))
    denominator = probability.sum((0, 2, 3)) + truth.sum((0, 2, 3))
    keep = torch.arange(logits.shape[1], device=logits.device) != ignore_index
    dice = (2*intersection + 1e-6) / (denominator + 1e-6)
    return ce + (1-dice[keep]).mean()


def ordinal_loss(logits, target, ordinal_weight=0.2):
    expected = (logits.softmax(-1) * torch.arange(logits.shape[-1], device=logits.device)).sum(-1)
    return F.cross_entropy(logits, target) + ordinal_weight * F.mse_loss(expected, target.float())


def nuclei_loss(outputs, target):
    valid = target["valid"].bool()
    foreground = target["foreground"].float()
    bce = F.binary_cross_entropy_with_logits(outputs["foreground"].squeeze(1), foreground, reduction="none")
    distance = F.smooth_l1_loss(outputs["distance"].squeeze(1), target["distance"], reduction="none")
    cell_types = target["types"].clone().long().masked_fill(~valid, -1)
    typed = cell_types >= 0
    type_loss = (F.cross_entropy(outputs["types"], cell_types, ignore_index=-1)
                 if typed.any() else outputs["types"].sum()*0)
    return (bce*valid).sum()/valid.sum().clamp_min(1) + (distance*valid).sum()/valid.sum().clamp_min(1) + type_loss
