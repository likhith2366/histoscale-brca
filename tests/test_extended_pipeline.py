import json
import zipfile
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from histoscale.aggregation import aggregate
from histoscale.annotation_conversion import convert_channels
from histoscale.archive import extract_zip
from histoscale.calibration import apply_temperature, calibration_scores, fit_temperature
from histoscale.datasets import Patches
from histoscale.engine import forward, batch_count
from histoscale.instance_merge import InstanceMerger
from histoscale.models import AttentionUNet
from histoscale.random_state import capture, restore
from histoscale.reporting import write_report


def test_registered_context_and_feature_forward(tmp_path):
    image = tmp_path/"image.png"; mask = tmp_path/"mask.png"; vector = tmp_path/"feature.npy"
    Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(image)
    Image.fromarray(np.ones((32, 32), dtype=np.uint8)).save(mask)
    np.save(vector, np.ones(8, dtype=np.float32))
    frame = pd.DataFrame([{"image_path": str(image), "mask_path": str(mask), "context_path": str(image),
                           "tile_embedding_path": str(vector), "stain": "HE", "context_factor": 2.}])
    config = {"context_input": "wider_field", "context_factor": 2., "model": {"embedding_dim": 8}}
    inputs, target = Patches(frame, "segmentation", 32, False, 3, config)[0]
    batch = {key: value[None] for key, value in inputs.items()}
    model = AttentionUNet(classes=3, base=8, embedding_dim=8)
    assert forward(model, batch).shape == (1, 3, 32, 32)
    assert batch_count(batch) == 1 and target.shape == (32, 32)


def test_overlapping_instances_are_counted_once(tmp_path):
    merger = InstanceMerger(tmp_path, 12, 8, min_intersection=2)
    left = np.zeros((8, 8), dtype=np.int32); left[2:6, 4:7] = 1
    right = np.zeros((8, 8), dtype=np.int32); right[2:6, 0:3] = 10
    merger.add(0, 0, left); merger.add(4, 0, right)
    records, audit = merger.finish()
    assert len(records) == 1 and audit["matched_overlaps"] == 1
    assert records[0]["area_pixels"] == 12


def test_distinct_nonoverlapping_nuclei_remain_separate(tmp_path):
    merger = InstanceMerger(tmp_path, 12, 8, min_intersection=2)
    left = np.zeros((8, 8), dtype=np.int32); left[2:4, 1:3] = 1
    right = np.zeros((8, 8), dtype=np.int32); right[2:4, 5:7] = 1
    merger.add(0, 0, left); merger.add(4, 0, right)
    assert len(merger.finish()[0]) == 2


def test_unknown_annotation_coverage_excludes_whole_object():
    mask = np.zeros((4, 4, 3), dtype=np.uint8)
    mask[1:3, 1:3, 0] = 4; mask[1:3, 1:3, 1] = 7
    coverage = np.ones((4, 4), dtype=np.uint8); coverage[1, 1] = 0
    layout = {"semantic_channel": 0, "instance_channels": [{"index": 1, "multiplier": 1}], "type_map": {"4": 0}}
    instances, types, valid = convert_channels(mask, coverage, layout)
    assert not valid[instances == 7].any()
    assert (types[instances == 7] == 255).all()


def test_archive_traversal_is_rejected_before_writes(tmp_path):
    source = tmp_path/"bad.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("../escape.txt", "untrusted")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_zip(source, tmp_path/"output")
    assert not (tmp_path/"escape.txt").exists()


def test_specimen_labels_cannot_be_silently_combined():
    records = [dict(dataset="IHC", patient_id="case", slide_id=str(i), specimen_id="s", label=i,
                    probabilities=[.7, .3]) for i in range(2)]
    with pytest.raises(ValueError, match="Conflicting"):
        aggregate(records, "specimen_id")


def test_temperature_fits_finite_probabilities():
    logits = np.array([[4., 0.], [4., 0.], [0., 4.], [0., 4.]])
    labels = np.array([0, 1, 1, 0])
    result = fit_temperature(logits, labels)
    probabilities = apply_temperature(logits, result["temperature"])
    assert np.allclose(probabilities.sum(1), 1)
    assert result["validation_nll_after"] <= result["validation_nll_before"]
    assert np.isfinite(calibration_scores(labels, probabilities)["ece"])


def test_rng_state_restores_next_draw():
    state = capture()
    expected = torch.rand(3)
    restore([state], 0, 1)
    assert torch.equal(torch.rand(3), expected)


def test_report_escapes_untrusted_labels(tmp_path):
    source = tmp_path/"metrics.json"
    source.write_text(json.dumps({"task": "<script>alert(1)</script>", "metrics": {"score": .5}}))
    target = tmp_path/"report.html"
    write_report([source], target)
    assert "<script>" not in target.read_text()
    assert "&lt;script&gt;" in target.read_text()
