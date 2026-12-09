"""Image filters with ONE interface: float image in [0, 1] -> float image in [0, 1].

Every filter keeps the image size and returns float32 values in [0, 1], so filters
can be swapped, chained (applied one after another) or stacked (as channels).

Setup names are also the recipes (and the cache folder names):
    raw, gamma_0.7, log, he, clahe_2_8 (clip 2, 8x8 tiles), sobel, prewitt, laplacian
    chain_gamma_0.7__clahe_2_8      -> gamma 0.7, then CLAHE
    stack_raw__gamma_0.7__clahe_2_8 -> 3 channels: raw, gamma 0.7, CLAHE
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

Filter = Callable[[np.ndarray], np.ndarray]

# Single-filter setups cached in Phase 3, grouped as in the study.
FILTER_GROUPS: dict[str, list[str]] = {
    "baseline": ["raw"],
    "brightness": ["gamma_0.5", "gamma_0.7", "gamma_1.5", "log"],
    "contrast": ["he", "clahe_2_8", "clahe_4_8", "clahe_2_16", "clahe_4_16"],
    "edges": ["sobel", "prewitt", "laplacian"],
}
SINGLE_SETUPS: list[str] = [name for names in FILTER_GROUPS.values() for name in names]

EDGE_PERCENTILE = 99.5  # edge maps are scaled so this percentile becomes 1


# ---------------------------------------------------------------- helpers
def _check(image: np.ndarray) -> np.ndarray:
    """Validate the input: 2-D, float, values in [0, 1]."""
    if image.ndim != 2:
        raise ValueError(f"Filters expect a 2-D image, got shape {image.shape}")
    return image.astype(np.float32, copy=False)


def _finish(image: np.ndarray) -> np.ndarray:
    """Return float32 in [0, 1] with no NaNs."""
    return np.clip(np.nan_to_num(image, nan=0.0), 0.0, 1.0).astype(np.float32)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """[0, 1] float -> 0..255 uint8 (rounded)."""
    return np.round(np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)


def scale_by_percentile(image: np.ndarray, percentile: float = EDGE_PERCENTILE) -> np.ndarray:
    """Divide by the given percentile (if > 0) and clip to [0, 1]."""
    high = float(np.percentile(image, percentile))
    return _finish(image / high) if high > 0 else np.zeros_like(image, dtype=np.float32)


# ---------------------------------------------------------------- brightness
def identity(image: np.ndarray) -> np.ndarray:
    """No filter (the raw baseline)."""
    return _finish(_check(image))


def gamma(image: np.ndarray, g: float) -> np.ndarray:
    """Power-law transform out = in ** g. g < 1 brightens dark areas, g > 1 darkens."""
    return _finish(np.power(_check(image), g))


def log_transform(image: np.ndarray) -> np.ndarray:
    """Log transform s = c * log(1 + r) with r in 0..255 and c = 255 / log(256), on [0, 1].

    Written for [0, 1]: out = log(1 + 255 * x) / log(256). Input 0 -> 0, input 1 -> 1,
    dark values are strongly brightened (0.1 -> 0.59). It never darkens the image.
    """
    return _finish(np.log1p(255.0 * _check(image)) / np.log(256.0))


# ---------------------------------------------------------------- contrast
def hist_equalise(image: np.ndarray) -> np.ndarray:
    """Global histogram equalisation (OpenCV, 256 levels). Black background stays black."""
    return _finish(cv2.equalizeHist(to_uint8(_check(image))) / 255.0)


def clahe(image: np.ndarray, clip: float, tiles: int) -> np.ndarray:
    """CLAHE: local histogram equalisation in a tiles x tiles grid, contrast limited by clip."""
    op = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tiles), int(tiles)))
    return _finish(op.apply(to_uint8(_check(image))) / 255.0)


# ---------------------------------------------------------------- edges
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)


def sobel(image: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude, scaled per image (99.5th percentile -> 1)."""
    img = _check(image)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return scale_by_percentile(np.hypot(gx, gy))


def prewitt(image: np.ndarray) -> np.ndarray:
    """Prewitt gradient magnitude, scaled per image (99.5th percentile -> 1)."""
    img = _check(image)
    gx = cv2.filter2D(img, cv2.CV_32F, PREWITT_X)
    gy = cv2.filter2D(img, cv2.CV_32F, PREWITT_X.T)
    return scale_by_percentile(np.hypot(gx, gy))


def laplacian(image: np.ndarray) -> np.ndarray:
    """Absolute Laplacian (second derivative, 3x3), scaled per image (99.5th percentile -> 1)."""
    return scale_by_percentile(np.abs(cv2.Laplacian(_check(image), cv2.CV_32F, ksize=3)))


# ---------------------------------------------------------------- names -> filters
def get_filter(name: str) -> Filter:
    """Turn a setup name into a filter function (see module docstring for names)."""
    if name.startswith("chain_"):
        return make_chain(name.removeprefix("chain_").split("__"))
    if name.startswith("stack_"):
        raise ValueError("Stacks give several channels: use apply_stack() instead")
    if name == "raw":
        return identity
    if name == "log":
        return log_transform
    if name == "he":
        return hist_equalise
    if name in ("sobel", "prewitt", "laplacian"):
        return {"sobel": sobel, "prewitt": prewitt, "laplacian": laplacian}[name]
    if name.startswith("gamma_"):
        g = float(name.removeprefix("gamma_"))
        return lambda image: gamma(image, g)
    if name.startswith("clahe_"):
        clip, tiles = name.removeprefix("clahe_").split("_")
        return lambda image: clahe(image, float(clip), int(tiles))
    raise ValueError(f"Unknown filter name: {name!r}")


def make_chain(names: list[str]) -> Filter:
    """A filter that applies the named filters one after another (left to right)."""
    steps = [get_filter(n) for n in names]

    def chain(image: np.ndarray) -> np.ndarray:
        for step in steps:
            image = step(image)
        return image

    return chain


def stack_parts(name: str) -> list[str]:
    """'stack_raw__gamma_0.7' -> ['raw', 'gamma_0.7']."""
    if not name.startswith("stack_"):
        raise ValueError(f"Not a stack name: {name!r}")
    return name.removeprefix("stack_").split("__")


def apply_stack(image: np.ndarray, names: list[str]) -> np.ndarray:
    """Apply several filters to the same image and stack them as channels (H x W x C)."""
    return np.stack([get_filter(n)(image) for n in names], axis=-1)
