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


def overfitting_summary(history: pd.DataFrame) -> dict:
    """How much one run overfits, from its history.csv.

    best_val_loss: lowest validation loss (what best.pt keeps).
    gap_at_best: val loss - train loss at that epoch (big = memorising the training set).
    val_loss_rise: last val loss - best val loss (how much it got worse while training on).
    Note: train loss is measured WITH augmentation/dropout/label smoothing, so a variant
    that adds those has a higher train loss by design; compare mainly best_val_loss.
    """
    best = history.loc[history["val_loss"].idxmin()]
    return {
        "best_epoch": int(best["epoch"]),
        "best_val_loss": float(best["val_loss"]),
        "val_accuracy": float(best["val_accuracy"]),
        "val_macro_f1": float(best["val_macro_f1"]),
        "gap_at_best": float(best["val_loss"] - best["train_loss"]),
        "val_loss_rise": float(history["val_loss"].iloc[-1] - best["val_loss"]),
        "epochs_run": int(history["epoch"].max()),
    }


def tuning_table(models_root: Path, model_names: list[str], setup: str = "raw") -> pd.DataFrame:
    """One row per (variant, model) found under models/tuning/, best val loss first."""
    rows = []
    for folder in sorted((Path(models_root) / "tuning").glob("*")):
        for model in model_names:
            hist = folder / model / setup / "seed_0" / "history.csv"
            if hist.exists():
                summary = overfitting_summary(pd.read_csv(hist))
                rows.append({"variant": folder.name, "model": model, **summary})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values(["model", "best_val_loss"]).reset_index(drop=True).round(3)


# ---------------------------------------------------------------- Phase 6: single filters
SCREEN_MODELS = ("efficientnet_b0", "resnet50")


def filter_ranking(runs: pd.DataFrame, models: tuple[str, ...] = SCREEN_MODELS) -> pd.DataFrame:
    """One row per setup: macro F1 and val loss per model, change vs raw, and mean rank.

    Rule (fixed before seeing the results): rank setups by the mean macro F1 of the
    screening models; ties are broken by the lower mean validation loss.
    """
    from brain_mri_preprocessing.filters import FILTER_GROUPS

    group_of = {s: g for g, setups in FILTER_GROUPS.items() for s in setups}
    df = runs[runs["model"].isin(models) & (runs["seed"] == 0)]
    f1 = df.pivot_table(index="setup", columns="model", values="val_macro_f1")
    loss = df.pivot_table(index="setup", columns="model", values="val_loss")
    table = pd.DataFrame(index=f1.index)
    table["group"] = [group_of.get(s, "other") for s in table.index]
    for m in models:
        table[f"f1_{m}"] = f1[m]
        table[f"d_f1_{m}"] = f1[m] - f1.loc["raw", m]
    table["mean_f1"] = f1[list(models)].mean(axis=1)
    table["mean_val_loss"] = loss[list(models)].mean(axis=1)
    table["d_mean_f1"] = table["mean_f1"] - table.loc["raw", "mean_f1"]
    table["both_beat_raw"] = (f1[list(models)] > f1.loc["raw", list(models)]).all(axis=1)
    table = table.sort_values(["mean_f1", "mean_val_loss"], ascending=[False, True])
    table.insert(0, "rank", range(1, len(table) + 1))
    return table.reset_index()


def model_rank_correlation(
    runs: pd.DataFrame, models: tuple[str, ...] = SCREEN_MODELS
) -> tuple[float, float]:
    """Spearman correlation (rho, p-value) of how two models rank the setups by macro F1.

    High rho = both models agree which filters help, so the ranking is not model-specific.
    """
    from scipy.stats import spearmanr

    df = runs[runs["model"].isin(models) & (runs["seed"] == 0)]
    f1 = df.pivot_table(index="setup", columns="model", values="val_macro_f1").dropna()
    rho, p = spearmanr(f1[models[0]], f1[models[1]])
    return float(rho), float(p)


def select_winners(ranking: pd.DataFrame, per_group: int = 2) -> dict[str, list[str]]:
    """Top ``per_group`` setups of each filter group (brightness, contrast, edges)."""
    winners = {}
    for group in ("brightness", "contrast", "edges"):
        rows = ranking[ranking["group"] == group]
        winners[group] = rows.head(per_group)["setup"].tolist()
    return winners
