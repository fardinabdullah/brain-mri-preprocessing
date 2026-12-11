"""Results summaries: tables, warning flags and time estimates."""

import pandas as pd

from brain_mri_preprocessing import results


def fake_runs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": ["efficientnet_b0", "resnet50", "densenet121", "swin_tiny"],
            "setup": ["raw"] * 4,
            "seed": [0] * 4,
            "val_accuracy": [0.93, 0.995, 0.55, 0.90],
            "val_macro_f1": [0.92, 0.99, 0.50, 0.89],
            "val_roc_auc": [0.98, 1.0, 0.70, 0.97],
            "val_loss": [0.2, 0.02, 1.0, 0.3],
            "best_epoch": [12, 1, 40, 15],
            "epochs_run": [20, 9, 40, 23],
            "train_minutes": [5.0, 7.0, 8.0, 10.0],
            "limit": [None] * 4,
            "device": ["Tesla T4"] * 3 + ["cpu"],
        }
    )


def test_run_table_sorted_by_f1() -> None:
    table = results.run_table(fake_runs())
    assert table["model"].tolist()[0] == "resnet50"
    assert table["val_macro_f1"].is_monotonic_decreasing


def test_warning_flags() -> None:
    flags = results.warning_flags(fake_runs())
    by_model = flags.groupby("model")["warning"].apply(list).to_dict()
    assert any("99 %" in w for w in by_model["resnet50"])
    assert any("best epoch = 1" in w for w in by_model["resnet50"])
    assert any("60 %" in w for w in by_model["densenet121"])
    assert any("still improving" in w for w in by_model["densenet121"])
    assert by_model["swin_tiny"] == ["not trained on GPU"]
    assert "efficientnet_b0" not in by_model


def test_estimate_gpu_hours() -> None:
    est = results.estimate_gpu_hours(fake_runs(), {"P": {"efficientnet_b0": 12}})
    assert est.loc[0, "gpu_hours"] == 1.0  # 12 runs x 5 min
    assert est.iloc[-1]["phase"] == "TOTAL"


def _phase6_runs() -> pd.DataFrame:
    f1 = {
        "raw": (0.93, 0.94),
        "gamma_0.7": (0.95, 0.96),
        "gamma_1.5": (0.92, 0.93),
        "log": (0.91, 0.90),
        "clahe_2_8": (0.94, 0.95),
        "he": (0.90, 0.92),
        "sobel": (0.85, 0.86),
        "laplacian": (0.80, 0.82),
    }
    rows = []
    for setup, (a, b) in f1.items():
        rows.append({"model": "efficientnet_b0", "setup": setup, "seed": 0,
                     "val_macro_f1": a, "val_loss": 1 - a})  # fmt: skip
        rows.append({"model": "resnet50", "setup": setup, "seed": 0,
                     "val_macro_f1": b, "val_loss": 1 - b})  # fmt: skip
    return pd.DataFrame(rows)


def test_filter_ranking_orders_and_compares_with_raw() -> None:
    table = results.filter_ranking(_phase6_runs())
    assert table.loc[0, "setup"] == "gamma_0.7" and table.loc[0, "rank"] == 1
    raw = table[table.setup == "raw"].iloc[0]
    assert raw["d_mean_f1"] == 0 and not raw["both_beat_raw"]
    top = table[table.setup == "gamma_0.7"].iloc[0]
    assert top["both_beat_raw"] and abs(top["d_mean_f1"] - 0.02) < 1e-9


def test_rank_correlation_and_winners() -> None:
    runs = _phase6_runs()
    rho, _ = results.model_rank_correlation(runs)
    assert rho > 0.9
    winners = results.select_winners(results.filter_ranking(runs))
    assert winners == {
        "brightness": ["gamma_0.7", "gamma_1.5"],
        "contrast": ["clahe_2_8", "he"],
        "edges": ["sobel", "laplacian"],
    }
