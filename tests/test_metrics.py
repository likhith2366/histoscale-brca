import numpy as np
import pytest
from histoscale.metrics import confusion_pixels, tissue_scores, panoptic_quality, classification_scores


def test_outside_roi_is_ignored():
    truth = np.array([[0, 1], [2, 2]])
    prediction = np.array([[2, 1], [2, 2]])
    result = tissue_scores(confusion_pixels(prediction, truth, 3))
    assert result["macro_dice"] == 1
    assert result["miou"] == 1


def test_missed_nucleus_and_perfect_instance():
    truth = np.array([[1, 1, 0], [0, 0, 2]])
    prediction = np.array([[5, 5, 0], [0, 0, 0]])
    result = panoptic_quality(truth, prediction)
    assert result["tp"] == 1 and result["fn"] == 1
    assert result["pq"] == pytest.approx(2/3)


def test_her2_accuracy_equals_exact_agreement():
    result = classification_scores([0, 1, 2, 3], np.eye(4), ordinal=True)
    assert result["exact_agreement"] == result["accuracy"] == 1
