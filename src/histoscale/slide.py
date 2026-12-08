"""Shared WSI geometry in selected-level pixels and base-level coordinates."""
from PIL import Image
from .preprocessing import flatten_white


def read_context(slide, x, y, width, height, level, factor=2., output_size=256):
    if factor <= 1 or output_size <= 0:
        raise ValueError("Wider-field context needs factor > 1 and a positive size")
    scale = slide.level_downsamples[level]
    wide_w, wide_h = round(width*factor), round(height*factor)
    left, top = x+(width-wide_w)/2, y+(height-wide_h)/2
    image = slide.read_region((round(left*scale), round(top*scale)), level, (wide_w, wide_h))
    return flatten_white(image).resize((output_size, output_size), Image.Resampling.BILINEAR)
