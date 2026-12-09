"""The predictor interface keeps its promise for any kind of input image."""

import numpy as np
import pytest

from brain_mri_preprocessing.predictor import (
    CLASSES,
    DummyPredictor,
    overlay_heatmap,
    to_gray_float,
)

INPUTS = {
    "gray_uint8": np.random.default_rng(0).integers(0, 256, (200, 180), dtype=np.uint8),
    "rgb_uint8": np.random.default_rng(1).integers(0, 256, (200, 180, 3), dtype=np.uint8),
    "rgba_uint8": np.random.default_rng(2).integers(0, 256, (200, 180, 4), dtype=np.uint8),
    "gray_float": np.random.default_rng(3).random((200, 180)).astype(np.float32),
}


@pytest.mark.parametrize("name", INPUTS)
def test_to_gray_float_range_and_shape(name: str) -> None:
    out = to_gray_float(INPUTS[name])
    assert out.shape == (200, 180)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


@pytest.mark.parametrize("name", INPUTS)
def test_dummy_prediction_is_valid(name: str) -> None:
    pred = DummyPredictor().predict(INPUTS[name])
    assert set(pred.probabilities) == set(CLASSES)
    assert sum(pred.probabilities.values()) == pytest.approx(1.0)
    assert pred.label in CLASSES
    assert pred.heatmap.shape == (200, 180)
    assert 0.0 <= pred.heatmap.min() and pred.heatmap.max() <= 1.0
    assert not np.isnan(pred.heatmap).any()


def test_overlay_is_rgb_uint8_same_size() -> None:
    image = INPUTS["gray_uint8"]
    heatmap = np.random.default_rng(4).random((14, 14)).astype(np.float32)  # small, like Grad-CAM
    out = overlay_heatmap(image, heatmap)
    assert out.shape == (200, 180, 3)
    assert out.dtype == np.uint8


def test_bad_shape_raises() -> None:
    with pytest.raises(ValueError):
        to_gray_float(np.zeros((2, 3, 4, 5)))
