"""One predictor interface for the demo website.

Every predictor takes an MRI slice and returns class probabilities plus a
Grad-CAM-style heatmap. The website only uses this interface, so the
placeholder ``DummyPredictor`` can later be replaced by the real model
without changing the app.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

# The three tumour classes in the Figshare dataset (Jun Cheng et al.).
CLASSES: tuple[str, ...] = ("glioma", "meningioma", "pituitary")


@dataclass(frozen=True)
class Prediction:
    """Result of one prediction.

    Attributes:
        probabilities: class name -> probability; the values sum to 1.
        heatmap: float array in [0, 1] with the same height/width as the input.
            High values = regions that influenced the prediction most.
    """

    probabilities: dict[str, float]
    heatmap: np.ndarray

    @property
    def label(self) -> str:
        """Class with the highest probability."""
        return max(self.probabilities, key=self.probabilities.__getitem__)

    @property
    def confidence(self) -> float:
        """Probability of the predicted class."""
        return self.probabilities[self.label]


def to_gray_float(image: np.ndarray) -> np.ndarray:
    """Convert a grayscale/RGB/RGBA image (uint8 or float) to a 2-D float image in [0, 1]."""
    image = np.asarray(image)
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = image[:, :, :3]
        image = image.mean(axis=2) if image.shape[2] == 3 else image[:, :, 0]
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D or 3-D image, got shape {image.shape}")
    image = image.astype(np.float32)
    if image.max() > 1.0:
        image = image / 255.0
    return np.clip(image, 0.0, 1.0)


class Predictor(ABC):
    """Interface every predictor follows: MRI image in, Prediction out."""

    classes: tuple[str, ...] = CLASSES

    @abstractmethod
    def predict(self, image: np.ndarray) -> Prediction:
        """Predict the tumour class of one MRI slice (any size, gray or RGB)."""


class DummyPredictor(Predictor):
    """Placeholder that returns fixed fake results. NOT a real model.

    Used so the website works before any model is trained (Phase 1).
    """

    FAKE_PROBABILITIES: dict[str, float] = {"glioma": 0.62, "meningioma": 0.28, "pituitary": 0.10}

    def predict(self, image: np.ndarray) -> Prediction:
        """Return the same probabilities for every image and a centred blob heatmap."""
        gray = to_gray_float(image)
        return Prediction(
            probabilities=dict(self.FAKE_PROBABILITIES),
            heatmap=_centre_blob(*gray.shape),
        )


def _centre_blob(height: int, width: int, sigma: float = 0.2) -> np.ndarray:
    """Gaussian blob in the image centre, values in [0, 1] (fake heatmap)."""
    y = np.linspace(-0.5, 0.5, height)[:, None]
    x = np.linspace(-0.5, 0.5, width)[None, :]
    blob = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return (blob / blob.max()).astype(np.float32)


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Colour the heatmap (blue = low, red = high) and blend it over the image.

    Returns an RGB uint8 image with the same height/width as ``image``.
    """
    gray = to_gray_float(image)
    heatmap = cv2.resize(heatmap.astype(np.float32), (gray.shape[1], gray.shape[0]))
    heat_u8 = (np.clip(heatmap, 0.0, 1.0) * 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base_rgb = np.repeat((gray * 255).astype(np.uint8)[:, :, None], 3, axis=2)
    return cv2.addWeighted(base_rgb, 1.0 - alpha, heat_rgb, alpha, 0.0)
