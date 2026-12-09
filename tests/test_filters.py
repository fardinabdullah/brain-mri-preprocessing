"""Every filter keeps the interface: [0, 1] float in -> [0, 1] float32 out, same shape, no NaN."""

import numpy as np
import pytest

from brain_mri_preprocessing import filters as flt
from brain_mri_preprocessing.preprocess import resize, scale_to_unit


def fake_mri(size: int = 64, seed: int = 0) -> np.ndarray:
    """Dark background, a mid-grey 'brain' disc and a bright 'tumour' spot, plus noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] / size
    img = np.zeros((size, size), np.float32)
    img[(yy - 0.5) ** 2 + (xx - 0.5) ** 2 < 0.16] = 0.35
    img[(yy - 0.4) ** 2 + (xx - 0.6) ** 2 < 0.01] = 0.9
    return np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1).astype(np.float32)


EXTRA_NAMES = ["chain_gamma_0.7__clahe_2_8", "chain_log__sobel"]


@pytest.mark.parametrize("name", flt.SINGLE_SETUPS + EXTRA_NAMES)
def test_filter_interface(name: str) -> None:
    image = fake_mri()
    out = flt.get_filter(name)(image)
    assert out.shape == image.shape
    assert out.dtype == np.float32
    assert not np.isnan(out).any()
    assert out.min() >= 0.0 and out.max() <= 1.0


@pytest.mark.parametrize("name", flt.SINGLE_SETUPS)
def test_filter_handles_black_and_white_images(name: str) -> None:
    for value in (0.0, 1.0):
        out = flt.get_filter(name)(np.full((32, 32), value, np.float32))
        assert not np.isnan(out).any() and out.min() >= 0.0 and out.max() <= 1.0


@pytest.mark.parametrize("name", flt.SINGLE_SETUPS)
def test_filter_does_not_change_input(name: str) -> None:
    image = fake_mri()
    copy = image.copy()
    flt.get_filter(name)(image)
    np.testing.assert_array_equal(image, copy)


def test_log_transform_brightens_and_is_not_black() -> None:
    """The old project's bug: the log transform turned the image almost black."""
    image = fake_mri()
    out = flt.log_transform(image)
    assert out.mean() > image.mean()  # brighter overall, not darker
    assert out.max() > 0.9  # still uses the full range
    assert flt.log_transform(np.array([[0.0, 1.0]], np.float32)).tolist() == [[0.0, 1.0]]
    dark = np.array([[0.02, 0.1]], np.float32)
    assert (flt.log_transform(dark) > 3 * dark).all()  # dark areas strongly brightened
    ramp = np.linspace(0, 1, 101, dtype=np.float32)[None, :]
    assert (np.diff(flt.log_transform(ramp)) >= 0).all()  # keeps the order of grey values


def test_gamma_direction() -> None:
    image = fake_mri()
    assert flt.gamma(image, 0.5).mean() > image.mean() > flt.gamma(image, 1.5).mean()


def test_histogram_equalisation_darkest_stays_black() -> None:
    image = fake_mri()
    out = flt.hist_equalise(image)
    assert out[image == image.min()].max() == 0.0  # darkest pixels -> 0
    assert out.max() == 1.0
    order = np.argsort(image, axis=None)
    assert (np.diff(out.ravel()[order]) >= 0).all()  # keeps the order of grey values


def test_clahe_increases_local_contrast() -> None:
    image = fake_mri()
    assert flt.clahe(image, 4, 8).std() > image.std()


def test_edges_are_high_at_borders_low_inside() -> None:
    image = np.zeros((64, 64), np.float32)
    image[:, 32:] = 1.0  # one vertical edge
    for edge in (flt.sobel, flt.prewitt, flt.laplacian):
        out = edge(image)
        assert out[:, 30:34].max() == 1.0
        assert out[:, :25].max() == 0.0 and out[:, 40:].max() == 0.0


def test_chain_applies_in_order() -> None:
    image = fake_mri()
    expected = flt.clahe(flt.gamma(image, 0.7), 2, 8)
    np.testing.assert_allclose(flt.get_filter("chain_gamma_0.7__clahe_2_8")(image), expected)


def test_stack_gives_channels() -> None:
    names = flt.stack_parts("stack_raw__gamma_0.7__clahe_2_8")
    assert names == ["raw", "gamma_0.7", "clahe_2_8"]
    out = flt.apply_stack(fake_mri(), names)
    assert out.shape == (64, 64, 3)
    np.testing.assert_allclose(out[..., 0], fake_mri())


def test_unknown_names_fail() -> None:
    with pytest.raises(ValueError):
        flt.get_filter("blur")
    with pytest.raises(ValueError):
        flt.get_filter("stack_raw__log")


def test_rejects_rgb_input() -> None:
    with pytest.raises(ValueError):
        flt.gamma(np.zeros((8, 8, 3), np.float32), 0.7)


# ---------------------------------------------------------------- preprocessing
def test_scale_to_unit_percentile() -> None:
    image = np.arange(1000, dtype=np.int16).reshape(25, 40)
    out = scale_to_unit(image, high_percentile=99.5)
    assert out.min() == 0.0 and out.max() == 1.0
    assert (out == 1.0).sum() <= 6  # only the top 0.5 % is clipped
    assert scale_to_unit(np.full((4, 4), 7)).max() == 0.0


@pytest.mark.parametrize("size", [512, 256, 128])
def test_resize_to_256(size: int) -> None:
    assert resize(np.random.default_rng(0).random((size, size), np.float32)).shape == (256, 256)
