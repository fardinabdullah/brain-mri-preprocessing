"""Smoke test: the website builds and the Analyse function returns valid outputs."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

gr = pytest.importorskip("gradio")

APP_FILE = Path(__file__).resolve().parents[1] / "app" / "app.py"


@pytest.fixture(scope="module")
def app_module():
    spec = importlib.util.spec_from_file_location("demo_app", APP_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_builds(app_module) -> None:
    assert isinstance(app_module.build_demo(), gr.Blocks)


def test_examples_exist(app_module) -> None:
    assert len(app_module.EXAMPLES) >= 3


def test_analyse_outputs(app_module) -> None:
    image = np.full((256, 256), 100, dtype=np.uint8)
    confidences, headline, overlay = app_module.analyse(image)
    assert sum(confidences.values()) == pytest.approx(1.0)
    assert "Prediction" in headline
    assert overlay.shape == (256, 256, 3)


def test_analyse_without_image_shows_error(app_module) -> None:
    with pytest.raises(gr.Error):
        app_module.analyse(None)


def test_disclaimer_present(app_module) -> None:
    assert "Not a medical device" in app_module.DISCLAIMER
