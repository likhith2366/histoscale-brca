"""One preprocessing contract shared by patch training and semantic inference."""
import json
import numpy as np
from PIL import Image
from .stain import normalize


class Preprocessor:
    def __init__(self, config=None, stain="HE"):
        self.config = config or {}
        self.stain = stain
        self.reference = self.config.get("stain_reference_values")
        path = self.config.get("stain_reference")
        if self.reference is None and path:
            with open(path, encoding="utf-8") as stream:
                self.reference = json.load(stream)
        if self.reference and (stain != "HE" or self.reference.get("split") != "train"):
            raise ValueError("Macenko requires an H&E reference fitted on training data")

    def __call__(self, rgb):
        if self.reference:
            rgb = normalize(rgb, self.reference["stains"], self.reference["scale"], self.stain)
        return np.asarray(rgb, dtype=np.uint8)


def read_rgb(path, size=None):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if size:
            image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.array(image)


def flatten_white(image):
    """Composite transparent out-of-slide areas onto white, never black."""
    rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
