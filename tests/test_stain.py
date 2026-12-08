import numpy as np
import pytest
from histoscale.stain import estimate, normalize


def test_blank_image_rejected():
    with pytest.raises(ValueError, match="Insufficient tissue"):
        estimate(np.full((32, 32, 3), 255, dtype=np.uint8))


def test_ihc_cannot_use_he_reference():
    with pytest.raises(ValueError, match="forbidden"):
        normalize(np.zeros((8, 8, 3)), np.ones((3, 2)), np.ones(2), stain="HER2_IHC")
