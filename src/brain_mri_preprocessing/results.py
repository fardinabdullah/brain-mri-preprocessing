"""Summaries of results/runs.csv: tables, warning flags and Colab time estimates."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

METRIC_COLS = ["val_accuracy", "val_macro_f1", "val_roc_auc", "val_loss"]

# Remaining runs per phase and model (PLAN.md), used to estimate GPU time.
REMAINING_RUNS: dict[str, dict[str, int]] = {
    "Phase 6 (12 single filters)": {"efficientnet_b0": 12, "resnet50": 12},
    "Phase 7 (~12 chains)": {"efficientnet_b0": 12, "resnet50": 12},
    "Phase 8 (~6 stacks)": {"efficientnet_b0": 6, "resnet50": 6},
    "Phase 9 (4 setups x 3 seeds, minus done)": {
        "efficientnet_b0": 11,
        "resnet50": 11,
        "densenet121": 11,
        "swin_tiny": 11,
    },
}


def load_runs(results_csv: Path) -> pd.DataFrame:
    """Read runs.csv (one row per finished run)."""
    return pd.read_csv(results_csv)


def run_table(runs: pd.DataFrame, setup: str | None = None) -> pd.DataFrame:
    """Validation metrics and training time per run, best macro F1 first."""
    df = runs if setup is None else runs[runs["setup"] == setup]
    cols = ["model", "setup", "seed", *METRIC_COLS, "best_epoch", "epochs_run", "train_minutes"]
    return df[cols].sort_values("val_macro_f1", ascending=False).reset_index(drop=True)


def warning_flags(runs: pd.DataFrame, max_epochs: int = 40) -> pd.DataFrame:
    """Runs whose numbers look suspicious and should be checked before trusting them."""
    checks = {
        "val accuracy > 99 % (leakage or bug?)": runs["val_accuracy"] > 0.99,
        "val accuracy < 60 % (not learning?)": runs["val_accuracy"] < 0.60,
        "best epoch = 1 (overfits at once?)": runs["best_epoch"] == 1,
        "best epoch = last allowed epoch (still improving)": runs["best_epoch"] >= max_epochs,
        "partial data (limit set)": runs.get("limit", pd.Series(index=runs.index)).notna(),
        "not trained on GPU": ~runs["device"].astype(str).str.contains("Tesla|NVIDIA|GPU|L4|A100"),
    }
    rows = [
        {"model": r.model, "setup": r.setup, "seed": r.seed, "warning": name}
        for name, mask in checks.items()
        for r in runs[mask].itertuples()
    ]
    return pd.DataFrame(rows, columns=["model", "setup", "seed", "warning"])


def estimate_gpu_hours(runs: pd.DataFrame, plan: dict = REMAINING_RUNS) -> pd.DataFrame:
    """GPU hours per remaining phase, from the measured mean minutes per model."""
    minutes = runs.groupby("model")["train_minutes"].mean()
    rows = []
    for phase, counts in plan.items():
        total = sum(n * minutes.get(model, minutes.mean()) for model, n in counts.items())
        rows.append({"phase": phase, "runs": sum(counts.values()), "gpu_hours": total / 60})
    table = pd.DataFrame(rows)
    total_row = {
        "phase": "TOTAL",
        "runs": table["runs"].sum(),
        "gpu_hours": table["gpu_hours"].sum(),
    }
    return pd.concat([table, pd.DataFrame([total_row])], ignore_index=True).round(2)
