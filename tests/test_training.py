"""Data loading, models, metrics and a tiny end-to-end training run with resume (CPU)."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from brain_mri_preprocessing import data, models, train
from brain_mri_preprocessing.evaluate import compute_metrics

SETUPS = ["raw", "gamma_0.7", "sobel", "he", "log"]


@pytest.fixture
def fake_cache(tmp_path: Path) -> Path:
    """A tiny cache: 12 train / 6 val / 3 test images of 40x40 for a few setups."""
    rng = np.random.default_rng(0)
    root = tmp_path / "cache"
    for setup in SETUPS:
        folder = root / setup
        folder.mkdir(parents=True)
        for split, n in (("train", 12), ("val", 6), ("test", 3)):
            np.save(folder / f"{split}.npy", rng.integers(0, 256, (n, 40, 40), dtype=np.uint8))
            np.save(folder / f"{split}_labels.npy", np.arange(n) % 3)
            np.save(folder / f"{split}_ids.npy", np.arange(1, n + 1))
    return root


def tiny_config() -> dict:
    cfg = copy.deepcopy(train.load_train_config())
    cfg.update(image_size=32, batch_size=4, num_workers=0, warmup_epochs=1, patience=8)
    return cfg


# ---------------------------------------------------------------- data
def test_setup_channels() -> None:
    assert data.cache_setups("sobel") == ["sobel"]
    assert data.cache_setups("stack_raw__gamma_0.7__he") == ["raw", "gamma_0.7", "he"]
    assert data.num_channels("chain_gamma_0.7__clahe_2_8") == 3
    assert data.num_channels("stack_raw__gamma_0.7__he__sobel__log") == 5


@pytest.mark.parametrize(
    ("setup", "channels"),
    [("raw", 3), ("stack_raw__gamma_0.7__he", 3), ("stack_" + "__".join(SETUPS), 5)],
)
def test_dataset_shapes(fake_cache: Path, setup: str, channels: int) -> None:
    tf = data.build_transform(True, 32, data.num_channels(setup), {})
    ds = data.CachedDataset(fake_cache, setup, "train", tf)
    image, label = ds[0]
    assert len(ds) == 12 and image.shape == (channels, 32, 32) and label in (0, 1, 2)


def test_single_filter_is_copied_to_three_equal_channels(fake_cache: Path) -> None:
    ds = data.CachedDataset(fake_cache, "sobel", "val")  # no transform
    image, _ = ds[0]
    assert torch.equal(image[0], image[1]) and torch.equal(image[1], image[2])
    assert 0.0 <= image.min() and image.max() <= 1.0


def test_eval_transform_is_deterministic(fake_cache: Path) -> None:
    tf = data.build_transform(False, 32, 3, {})
    ds = data.CachedDataset(fake_cache, "raw", "val", tf)
    assert torch.equal(ds[1][0], ds[1][0])


def test_limit_keeps_every_class(fake_cache: Path) -> None:
    labels = np.repeat([0, 1, 2], 4)  # sorted by class, like the real cache
    np.save(fake_cache / "raw" / "train_labels.npy", labels)
    ds = data.CachedDataset(fake_cache, "raw", "train", limit=4)
    assert len(ds) == 4 and set(ds.labels) == {0, 1, 2}


def test_test_split_is_locked(fake_cache: Path) -> None:
    with pytest.raises(PermissionError):
        data.CachedDataset(fake_cache, "raw", "test")
    assert len(data.CachedDataset(fake_cache, "raw", "test", allow_test=True)) == 3


def test_mismatched_ids_raise(fake_cache: Path) -> None:
    np.save(fake_cache / "he" / "train_ids.npy", np.arange(100, 112))
    with pytest.raises(ValueError):
        data.CachedDataset(fake_cache, "stack_raw__he", "train")


# ---------------------------------------------------------------- models
@pytest.mark.parametrize("name", list(models.MODELS))
def test_models_output_three_classes(name: str) -> None:
    model = models.create_model(name, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 224, 224)).shape == (1, 3)


def test_extra_channels_start_from_average_rgb_weights() -> None:
    model = models.create_model("resnet50", pretrained=False)
    old = models.first_conv(model)[2].weight.detach().clone()
    models.set_input_channels(model, 5)
    new = models.first_conv(model)[2].weight
    assert new.shape[1] == 5
    expected = old.mean(dim=1) * 3 / 5
    for c in range(5):
        torch.testing.assert_close(new[:, c], expected)


# ---------------------------------------------------------------- metrics
def test_metrics_perfect_and_wrong() -> None:
    labels = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[labels] * 0.97 + 0.01
    m = compute_metrics(perfect, labels)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["roc_auc_macro"] == 1.0
    assert m["confusion_matrix"] == [[2, 0, 0], [0, 1, 0], [0, 0, 1]]
    wrong = np.eye(3)[(labels + 1) % 3] * 0.97 + 0.01
    assert compute_metrics(wrong, labels)["accuracy"] == 0.0
    assert compute_metrics(wrong, labels)["loss"] > m["loss"]


def test_warmup_cosine_schedule() -> None:
    assert train.warmup_cosine(0, 100, 10) == pytest.approx(0.1)
    assert train.warmup_cosine(10, 100, 10) == pytest.approx(1.0)
    assert train.warmup_cosine(100, 100, 10) == pytest.approx(0.0)


# ---------------------------------------------------------------- end to end
def test_resume_continues_from_last_epoch(fake_cache: Path, tmp_path: Path) -> None:
    spec = train.RunSpec("efficientnet_b0", "raw", seed=0)
    models_root, results = tmp_path / "models", tmp_path / "results" / "runs.csv"
    run = spec.folder(models_root)
    kwargs = {"device": "cpu", "workers": 0, "pretrained": False}
    cfg = tiny_config()

    # Make the run "crash" after epoch 1: stop it by raising inside the epoch-2 training.
    original = train.train_one_epoch
    calls = {"n": 0}

    def crash_on_second_epoch(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("simulated Colab disconnect")
        return original(*args, **kw)

    train.train_one_epoch = crash_on_second_epoch
    try:
        with pytest.raises(KeyboardInterrupt):
            train.train_run(spec, cfg, fake_cache, models_root, results, epochs=3, **kwargs)
    finally:
        train.train_one_epoch = original
    assert (run / "last.pt").exists() and not (run / "val_metrics.json").exists()
    assert len(pd.read_csv(run / "history.csv")) == 1

    # Restart: it must continue with epoch 2 and finish at epoch 3.
    metrics = train.train_run(spec, cfg, fake_cache, models_root, results, epochs=3, **kwargs)
    history = pd.read_csv(run / "history.csv")
    assert history["epoch"].tolist() == [1, 2, 3]
    assert not (run / "last.pt").exists()  # deleted when finished
    assert json.loads((run / "val_metrics.json").read_text())["n"] == 6
    assert 0.0 <= metrics["accuracy"] <= 1.0
    row = pd.read_csv(results)
    assert len(row) == 1 and row.loc[0, "epochs_run"] == 3 and row.loc[0, "model"] == spec.model

    # Running again skips the finished run.
    assert train.train_run(spec, cfg, fake_cache, models_root, results, **kwargs) == metrics


def test_copy_cache_locally_never_copies_test(fake_cache: Path, tmp_path: Path) -> None:
    local = tmp_path / "local"
    data.copy_cache_locally("stack_raw__he", fake_cache, local)
    for part in ("raw", "he"):
        names = sorted(p.name for p in (local / part).iterdir())
        assert "train.npy" in names and "val_labels.npy" in names
        assert not any(n.startswith("test") for n in names)
    ds = data.CachedDataset(local, "stack_raw__he", "val")
    assert len(ds) == 6


def test_phase5_experiment_file() -> None:
    specs = train.load_experiment("phase5_baselines")
    assert [s.model for s in specs] == ["efficientnet_b0", "resnet50", "densenet121", "swin_tiny"]
    assert {s.setup for s in specs} == {"raw"} and {s.seed for s in specs} == {0}


def test_experiment_typos_are_caught(tmp_path: Path) -> None:
    (tmp_path / "bad.yaml").write_text("runs:\n  - {model: resnet5, setup: raw, seed: 0}\n")
    with pytest.raises(ValueError):
        train.load_experiment("bad", tmp_path)


def test_phase5b_variants_are_valid() -> None:
    specs = train.load_experiment("phase5b_overfitting")
    variants = train.load_variants("phase5b_overfitting")
    cfg = train.load_train_config()
    assert len(specs) == 14 and {s.variant for s in specs} == set(variants)
    for spec in specs:
        run_cfg = train.run_settings(spec, cfg, variants)
        assert run_cfg["models"] == cfg["models"]  # nested merge keeps the rest
    lr = train.run_settings(specs[6], cfg, variants)["lr"]
    assert lr == {"default": 1.0e-4, "swin_tiny": 1.0e-4}


def test_merge_settings_does_not_change_base() -> None:
    base = {"a": 1, "aug": {"x": 1, "y": 2}}
    merged = train.merge_settings(base, {"aug": {"y": 3}})
    assert merged == {"a": 1, "aug": {"x": 1, "y": 3}} and base["aug"]["y"] == 2


def test_tuning_run_goes_to_its_own_folder_and_csv(tmp_path: Path) -> None:
    spec = train.RunSpec("resnet50", "raw", 0, "smooth")
    assert spec.folder(tmp_path) == tmp_path / "tuning" / "smooth" / "resnet50" / "raw" / "seed_0"
    assert spec.results_csv(tmp_path).name == "tuning_runs.csv"
    assert train.RunSpec("resnet50", "raw", 0).results_csv(tmp_path).name == "runs.csv"


def test_regularised_training_runs(fake_cache: Path, tmp_path: Path) -> None:
    cfg = train.merge_settings(
        tiny_config(),
        {
            "label_smoothing": 0.1,
            "drop_rate": 0.3,
            "drop_path_rate": 0.1,
            "augmentation": {"crop_scale": [0.7, 1.0], "intensity": 0.1},
        },
    )
    spec = train.RunSpec("resnet50", "raw", 0, "combined")
    train.train_run(
        spec, cfg, fake_cache, tmp_path / "models", spec.results_csv(tmp_path),
        device="cpu", epochs=1, workers=0, pretrained=False,
    )  # fmt: skip
    row = pd.read_csv(tmp_path / "tuning_runs.csv").iloc[0]
    assert row["variant"] == "combined"


def test_densenet_rejects_stochastic_depth() -> None:
    with pytest.raises(ValueError):
        models.create_model("densenet121", pretrained=False, drop_path_rate=0.1)


def test_phase6_experiment_covers_every_filter() -> None:
    specs = train.load_experiment("phase6_single_filters")
    single = [s for s in specs if s.setup != "raw"]
    assert len(specs) == 28 and len(single) == 24
    assert {s.model for s in single} == {"efficientnet_b0", "resnet50"}
    assert len({s.setup for s in single}) == 12 and all(s.variant == "" for s in specs)


def test_final_settings_use_label_smoothing() -> None:
    assert train.load_train_config()["label_smoothing"] == 0.1


def test_checkpoints_stay_local_and_best_is_copied_once(fake_cache: Path, tmp_path: Path) -> None:
    spec = train.RunSpec("efficientnet_b0", "raw", 0)
    drive_models, local = tmp_path / "drive" / "models", tmp_path / "local_ckpt"
    seen_in_drive = []
    original = train._atomic_save

    def record(obj, path):
        seen_in_drive.append(Path(path).is_relative_to(drive_models))
        return original(obj, path)

    train._atomic_save = record
    try:
        train.train_run(
            spec, tiny_config(), fake_cache, drive_models, tmp_path / "drive" / "runs.csv",
            device="cpu", epochs=2, workers=0, pretrained=False, checkpoint_root=local,
        )  # fmt: skip
    finally:
        train._atomic_save = original
    run = spec.folder(drive_models)
    assert seen_in_drive and not any(seen_in_drive)  # no checkpoint written to "Drive"
    assert (run / "best.pt").exists() and not (run / "last.pt").exists()
    assert not spec.folder(local).exists()  # local checkpoints cleaned up
    assert torch.load(run / "best.pt", weights_only=False)["model_name"] == spec.model


def test_prepare_local_cache_builds_only_train_and_val(tmp_path: Path) -> None:
    from test_figshare_and_duplicates import write_fake_mat

    mat_dir = tmp_path / "mat"
    mat_dir.mkdir()
    rows = []
    for i, split in enumerate(["train", "train", "train", "val", "val", "test"], start=1):
        image = np.random.default_rng(i).integers(0, 1000, (64, 64)).astype(np.int16)
        write_fake_mat(mat_dir / f"{i}.mat", image, label=i % 3 + 1, pid=f"P{i}")
        rows.append({"image_id": i, "file": f"{i}.mat", "split": split,
                     "class_name": ["meningioma", "glioma", "pituitary"][i % 3]})  # fmt: skip
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    pd.DataFrame(rows).to_csv(splits_dir / "split.csv", index=False)
    paths = {"work_root": tmp_path / "work", "raw": tmp_path / "no_zips",
             "work_mat": mat_dir, "splits": splits_dir}  # fmt: skip
    (tmp_path / "no_zips").mkdir()
    cache = data.prepare_local_cache(["raw", "stack_gamma_0.7__sobel"], paths)
    for part in ("raw", "gamma_0.7", "sobel"):
        assert (cache / part / "train.npy").exists() and (cache / part / "val.npy").exists()
        assert not (cache / part / "test.npy").exists()
    assert np.load(cache / "raw" / "train.npy").shape[0] == 3
