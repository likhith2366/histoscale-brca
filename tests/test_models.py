import torch
from histoscale.models import AttentionUNet, AttentionMIL, NucleiNet
from histoscale.losses import segmentation_loss


def test_unet_preserves_odd_spatial_dimensions():
    model = AttentionUNet(classes=3, base=8)
    output = model(torch.randn(1, 3, 33, 35))
    assert output.shape == (1, 3, 33, 35)


def test_attention_is_normalized_over_tiles():
    model = AttentionMIL(embedding_dim=8, hidden=16).eval()
    logits, attention = model(torch.randn(1, 7, 8), return_attention=True)
    assert logits.shape == (1, 2)
    assert torch.allclose(attention.sum(-1), torch.ones(1))


def test_all_ignored_mask_has_finite_zero_loss():
    logits = torch.randn(1, 3, 8, 8, requires_grad=True)
    loss = segmentation_loss(logits, torch.zeros(1, 8, 8, dtype=torch.long))
    assert loss.item() == 0
    loss.backward()


def test_nuclei_three_supervised_heads():
    result = NucleiNet(types=4, base=8)(torch.randn(1, 3, 32, 32))
    assert result["foreground"].shape == (1, 1, 32, 32)
    assert result["types"].shape == (1, 4, 32, 32)
