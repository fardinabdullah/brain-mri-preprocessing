"""Shared figure helpers: one style, saved as PNG + PDF."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from brain_mri_preprocessing.config import REPO_ROOT

CLASS_COLOURS = {"glioma": "#4C72B0", "meningioma": "#DD8452", "pituitary": "#55A868"}
DOCS_FIGURES = REPO_ROOT / "docs" / "figures"
DOCS_DPI = 90


def set_style() -> None:
    """Apply the project figure style."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )


def save_figure(fig: plt.Figure, name: str, figures_dir: Path, to_docs: bool = False) -> Path:
    """Save ``fig`` as <name>.png and <name>.pdf in figures_dir (and docs/figures if asked)."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    png = figures_dir / f"{name}.png"
    fig.savefig(png)
    fig.savefig(figures_dir / f"{name}.pdf")
    if to_docs:
        # Smaller copy for the README, so the Git repo stays light (< 1 MB per file).
        DOCS_FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(DOCS_FIGURES / png.name, dpi=DOCS_DPI)
    return png
