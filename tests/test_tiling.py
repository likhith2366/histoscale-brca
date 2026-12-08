import numpy as np
from histoscale.tiling import coordinates
from histoscale.stitching import ProbabilityStitcher


def test_irregular_edges_are_covered():
    covered = np.zeros((21, 29), dtype=bool)
    for x, y, w, h in coordinates(29, 21, 16, 5):
        covered[y:y+h, x:x+w] = True
    assert covered.all()


def test_overlap_and_unknown_pixels(tmp_path):
    stitch = ProbabilityStitcher(tmp_path, 8, 8, 2)
    probability = np.zeros((2, 4, 4), dtype=np.float32)
    probability[1] = 1
    stitch.add(0, 0, probability)
    stitch.add(2, 2, probability)
    mask = stitch.finish(tmp_path/"mask.npy")
    assert mask[2, 2] == 1
    assert mask[7, 7] == 255
