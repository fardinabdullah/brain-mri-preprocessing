"""Raw slice -> float image in [0, 1] at a fixed size (the input to every filter).

Order (Phase 3 decision): per-image percentile scaling on the full 512 x 512
slice, then resize to 256 x 256. Filters are applied AFTER this.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from brain_mri_preprocessing.figshare import read_slice

IMAGE_SIZE = 256
HIGH_PERCENTILE = 99.5


def scale_to_unit(image: np.ndarray, high_percentile: float = HIGH_PERCENTILE) -> np.ndarray:
    """Scale one image to [0, 1]: its minimum -> 0, its high percentile -> 1 (clipped above)."""
    img = image.astype(np.float32)
    low = float(img.min())
    high = float(np.percentile(img, high_percentile))
    if high <= low:
        return np.zeros_like(img)
    return np.clip((img - low) / (high - low), 0.0, 1.0)


def resize(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize to size x size (area averaging when shrinking, bilinear when enlarging)."""
    if image.shape == (size, size):
        return image
    shrinking = image.shape[0] > size
    method = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=method)


def load_unit_image(
    mat_path: Path, size: int = IMAGE_SIZE, high_percentile: float = HIGH_PERCENTILE
) -> np.ndarray:
    """Read one .mat slice and return a float32 [0, 1] image of shape (size, size)."""
    image = scale_to_unit(read_slice(mat_path).image, high_percentile)
    return np.clip(resize(image, size), 0.0, 1.0)
