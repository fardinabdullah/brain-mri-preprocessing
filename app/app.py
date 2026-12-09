"""Gradio demo website: brain tumour MRI classification.

Run on the laptop:  python app/app.py   then open http://127.0.0.1:7860
"""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import numpy as np

APP_DIR = Path(__file__).resolve().parent
# Make `src/` importable when the package is not pip-installed (e.g. on HF Spaces).
sys.path.insert(0, str(APP_DIR.parent / "src"))

from brain_mri_preprocessing.predictor import (  # noqa: E402
    DummyPredictor,
    Predictor,
    overlay_heatmap,
)

# Phase 11: replace DummyPredictor() with the real predictor. Nothing else changes.
PREDICTOR: Predictor = DummyPredictor()

EXAMPLES = sorted(str(p) for p in (APP_DIR / "examples").glob("*.png"))
REPO_URL = "https://github.com/fardinabdullah/brain-mri-preprocessing"

DISCLAIMER = (
    "⚠️ **Research demo only. Not a medical device.** "
    "Do not use it for diagnosis or any medical decision."
)
PLACEHOLDER_NOTE = (
    "🧪 **Placeholder model:** the model is not trained yet, so every image gets the "
    "same fake result. The real model will be plugged in later."
)

THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="sky", radius_size="md")
CSS = """
.gradio-container { max-width: 1100px !important; margin: auto; }
#disclaimer { border-left: 4px solid #f59e0b; padding: 8px 12px; background: #fffbeb; }
#disclaimer p { color: #78350f; }
"""


def analyse(image: np.ndarray | None) -> tuple[dict[str, float], str, np.ndarray | None]:
    """Run the predictor on one uploaded image and format the outputs for the page."""
    if image is None:
        raise gr.Error("Please upload an MRI image or click an example first.")
    pred = PREDICTOR.predict(image)
    confidences = {name.capitalize(): p for name, p in pred.probabilities.items()}
    headline = f"### Prediction: **{pred.label.capitalize()}** ({pred.confidence:.0%})"
    return confidences, headline, overlay_heatmap(image, pred.heatmap)


def _demo_tab() -> None:
    """Upload/example input on the left, prediction and heatmap on the right."""
    if isinstance(PREDICTOR, DummyPredictor):
        gr.Markdown(PLACEHOLDER_NOTE)
    with gr.Row(equal_height=False):
        with gr.Column(min_width=300):
            image_in = gr.Image(
                type="numpy",
                image_mode="L",
                sources=["upload", "clipboard"],
                label="MRI slice (T1 contrast-enhanced)",
                height=320,
            )
            run_btn = gr.Button("Analyse", variant="primary")
        with gr.Column(min_width=300):
            headline = gr.Markdown("### Prediction: –")
            confidence = gr.Label(num_top_classes=3, label="Confidence per class")
            heatmap = gr.Image(label="Heatmap: where the model looked", height=320)
    outputs = [confidence, headline, heatmap]
    run_btn.click(analyse, inputs=image_in, outputs=outputs)
    if EXAMPLES:
        gr.Examples(
            examples=EXAMPLES,
            inputs=image_in,
            outputs=outputs,
            fn=analyse,
            run_on_click=True,
            cache_examples=False,
            label="Examples (synthetic phantoms for now; click one)",
        )


HOW_IT_WORKS = """
## How it works
1. **Input:** one 2-D MRI slice (T1-weighted, contrast-enhanced).
2. **Preprocessing:** the image is resized and filtered. Which filter helps most
   is exactly what this study measures.
3. **Model:** a convolutional or transformer network outputs a probability
   for each class: **glioma**, **meningioma**, **pituitary tumour**.
4. **Heatmap (Grad-CAM):** shows which regions pushed the model towards its
   answer. Red = strong influence, blue = weak.

The data is split **by patient**, so no patient appears in both training and
test data. This avoids over-optimistic results.
"""

RESULTS = """
## Results
Coming soon. This tab will show the comparison of filters, filter chains and
stacked channels across models, with confidence intervals.
"""

ABOUT = f"""
## About
A research and portfolio project: *Which image preprocessing helps brain
tumour MRI classification?*

- **Code:** [{REPO_URL}]({REPO_URL})
- **Dataset:** Figshare brain tumour dataset (Jun Cheng et al.), 3 classes.
- **Origin:** extends an earlier group course project that I led.
  Credit to my teammates (see README).

Built by Fardin Abdullah, with AI assistance.
"""


def build_demo() -> gr.Blocks:
    """Create the full website (all tabs)."""
    with gr.Blocks(title="Brain Tumour MRI Classifier") as demo:
        gr.Markdown("# 🧠 Brain Tumour MRI Classifier")
        gr.Markdown(DISCLAIMER, elem_id="disclaimer")
        with gr.Tab("Demo"):
            _demo_tab()
        with gr.Tab("How it works"):
            gr.Markdown(HOW_IT_WORKS)
        with gr.Tab("Results"):
            gr.Markdown(RESULTS)
        with gr.Tab("About"):
            gr.Markdown(ABOUT)
    return demo


if __name__ == "__main__":
    build_demo().launch(theme=THEME, css=CSS)
