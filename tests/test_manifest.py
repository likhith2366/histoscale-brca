import pandas as pd
import pytest
from histoscale.manifest import assign_splits, canonical_case, validate


def frame():
    return pd.DataFrame([dict(dataset="BCSS", patient_id="TCGA-A1-A0SP-01", slide_id="slide1",
                              image_path="a.png", stain="HE", split="train"),
                         dict(dataset="NuCLS", patient_id="TCGA-A1-A0SP", slide_id="slide2",
                              image_path="b.png", stain="HE", split="test")])


def test_cross_dataset_tcga_leakage():
    with pytest.raises(ValueError, match="Patient leakage"):
        validate(frame())


def test_stable_group_split():
    result = assign_splits(frame())
    assert result.split.nunique() == 1
    reversed_result = assign_splits(frame().iloc[::-1])
    assert result.set_index("image_path").split.to_dict() == reversed_result.set_index("image_path").split.to_dict()


def test_namespace_non_tcga_patients():
    assert canonical_case("A", "123") != canonical_case("B", "123")
