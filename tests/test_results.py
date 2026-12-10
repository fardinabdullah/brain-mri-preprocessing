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
