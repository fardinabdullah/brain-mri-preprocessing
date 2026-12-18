"""Train one run = (model, setup, seed). Resumes automatically after a disconnect.

Run folder models/<model>/<setup>/seed_<n>/:
    config.yaml       all settings + git commit + versions
    history.csv       one row per epoch
    best.pt           weights of the epoch with the lowest validation loss
    last.pt           everything needed to resume (deleted when the run finishes)
    val_metrics.json  final validation metrics of best.pt

With ``checkpoint_root`` (used on Colab), last.pt and best.pt are written to a local
folder while training and best.pt is copied to the run folder ONCE at the end. Drive
keeps every replaced or deleted file in its trash, so rewriting big checkpoints on
Drive every epoch filled the 15 GB. Trade-off: after a full Colab disconnect the local
disk is gone, so the unfinished run restarts (finished runs are still skipped).
One row per finished run is added to results/runs.csv.

Example (laptop smoke test):
    python -m brain_mri_preprocessing.train --model efficientnet_b0 --setup raw \
        --seed 0 --limit 50 --epochs 1 --out G:/brain_mri_data/smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from brain_mri_preprocessing.config import REPO_ROOT, git_commit, load_paths
from brain_mri_preprocessing.data import (
    CachedDataset,
    build_transform,
    cache_setups,
    num_channels,
)
from brain_mri_preprocessing.evaluate import compute_metrics, predict
from brain_mri_preprocessing.models import count_parameters, create_model
from brain_mri_preprocessing.predictor import CLASSES

TRAIN_CONFIG = REPO_ROOT / "configs" / "train.yaml"


@dataclass(frozen=True)
class RunSpec:
    """What one run trains."""

    model: str
    setup: str
    seed: int
    variant: str = ""  # tuning runs only (settings changed by an experiment's "variants")

    def folder(self, models_root: Path) -> Path:
        """models/<model>/<setup>/seed_<n>, or models/tuning/<variant>/... for tuning runs."""
        root = Path(models_root)
        if self.variant:
            root = root / "tuning" / self.variant
        return root / self.model / self.setup / f"seed_{self.seed}"

    def results_csv(self, results_dir: Path) -> Path:
        """results/runs.csv for study runs, results/tuning_runs.csv for tuning runs."""
        return Path(results_dir) / ("tuning_runs.csv" if self.variant else "runs.csv")


def load_train_config(path: Path = TRAIN_CONFIG) -> dict:
    """Read configs/train.yaml."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


EXPERIMENTS_DIR = REPO_ROOT / "configs" / "experiments"


def merge_settings(base: dict, overrides: dict) -> dict:
    """Copy of ``base`` with ``overrides`` applied (nested dicts are merged, not replaced)."""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_settings(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_variants(name: str, folder: Path = EXPERIMENTS_DIR) -> dict[str, dict]:
    """The ``variants`` (name -> settings overrides) of an experiment; empty if none."""
    with open(Path(folder) / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f).get("variants") or {}


def run_settings(spec: RunSpec, cfg: dict, variants: dict[str, dict]) -> dict:
    """Training settings for one run: train.yaml plus its variant's overrides."""
    return merge_settings(cfg, variants[spec.variant]) if spec.variant else cfg


def load_experiment(name: str, folder: Path = EXPERIMENTS_DIR) -> list[RunSpec]:
    """Read configs/experiments/<name>.yaml and return its runs (checked for typos)."""
    with open(Path(folder) / f"{name}.yaml", encoding="utf-8") as f:
        runs = yaml.safe_load(f)["runs"]
    known_models = load_train_config()["models"]
    variants = load_variants(name, folder)
    specs = []
    for run in runs:
        if run["model"] not in known_models:
            raise ValueError(f"Unknown model {run['model']!r} in experiment {name!r}")
        variant = run.get("variant", "")
        if variant and variant not in variants:
            raise ValueError(f"Unknown variant {variant!r} in experiment {name!r}")
        specs.append(RunSpec(run["model"], run["setup"], int(run["seed"]), variant))
    if len(set(specs)) != len(specs):
        raise ValueError(f"Experiment {name!r} lists the same run twice")
    return specs


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (GPU results are seeded but not bit-identical)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def _seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker its own reproducible seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loaders(
    cache_root: Path, setup: str, cfg: dict, seed: int, limit: int | None, workers: int
) -> tuple[DataLoader, DataLoader]:
    """Train loader (shuffled, augmented) and validation loader (centre crop)."""
    channels = num_channels(setup)
    size, aug = cfg["image_size"], cfg["augmentation"]
    train_ds = CachedDataset(
        cache_root, setup, "train", build_transform(True, size, channels, aug), limit
    )
    val_ds = CachedDataset(
        cache_root, setup, "val", build_transform(False, size, channels, aug), limit
    )
    generator = torch.Generator().manual_seed(seed)
    common = {
        "batch_size": cfg["batch_size"],
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": _seed_worker,
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_ds, shuffle=True, drop_last=len(train_ds) > cfg["batch_size"],
        generator=generator, **common,
    )  # fmt: skip
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader


def warmup_cosine(step: int, total_steps: int, warmup_steps: int) -> float:
    """Learning-rate factor: linear warm-up to 1, then cosine decay to 0."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def environment_info() -> dict:
    """Versions and hardware, saved with every run."""
    return {
        "git_commit": git_commit(),
        "torch": str(torch.__version__),
        "timm": str(timm.__version__),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def _rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _atomic_save(obj: dict, path: Path) -> None:
    """Save to a temporary file first, so a disconnect never leaves a half-written file."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, criterion, device, amp) -> dict:
    """One pass over the training data. Returns mean loss and accuracy."""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp):
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item() * len(targets)
        correct += (logits.argmax(1) == targets).sum().item()
        seen += len(targets)
    return {"train_loss": total_loss / seen, "train_accuracy": correct / seen}


def append_run_row(results_csv: Path, row: dict) -> None:
    """Add (or replace) this run's row in results/runs.csv."""
    results_csv = Path(results_csv)
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if results_csv.exists():
        old = pd.read_csv(results_csv)
        same = (
            (old["model"] == row["model"])
            & (old["setup"] == row["setup"])
            & (old["seed"] == row["seed"])
        )
        if "variant" in old.columns:
            same &= old["variant"].fillna("").astype(str) == str(row.get("variant", ""))
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(results_csv, index=False)


def train_run(
    spec: RunSpec,
    cfg: dict,
    cache_root: Path,
    models_root: Path,
    results_csv: Path,
    *,
    device: str | None = None,
    limit: int | None = None,
    epochs: int | None = None,
    workers: int | None = None,
    pretrained: bool = True,
    checkpoint_root: Path | None = None,
) -> dict:
    """Train (or resume, or skip if finished) one run and return its validation metrics."""
    out = spec.folder(models_root)
    ckpt_dir = spec.folder(checkpoint_root) if checkpoint_root else out
    if (out / "val_metrics.json").exists():
        print(f"Already finished: {out}")
        return json.loads((out / "val_metrics.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(cfg["amp"]) and dev.type == "cuda"
    max_epochs = epochs or cfg["epochs"]
    workers = cfg["num_workers"] if workers is None else workers
    lr = cfg["lr"].get(spec.model, cfg["lr"]["default"])
    weights = cfg["models"][spec.model]
    set_seed(spec.seed)

    run_config = {
        "model": spec.model,
        "setup": spec.setup,
        "seed": spec.seed,
        "variant": spec.variant,
        "weights": weights,
        "in_channels": num_channels(spec.setup),
        "classes": list(CLASSES),
        "lr": lr,
        "max_epochs": max_epochs,
        "limit": limit,
        "train": cfg,
        "environment": environment_info(),
    }
    (out / "config.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False))

    train_loader, val_loader = make_loaders(cache_root, spec.setup, cfg, spec.seed, limit, workers)
    model = create_model(
        spec.model,
        num_channels(spec.setup),
        pretrained=pretrained,
        drop_rate=cfg.get("drop_rate", 0.0),
        drop_path_rate=cfg.get("drop_path_rate", 0.0),
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    steps = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: warmup_cosine(s, max_epochs * steps, cfg["warmup_epochs"] * steps),
    )
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    start_epoch, best_loss, bad_epochs, elapsed, best_epoch = 1, math.inf, 0, 0.0, 0
    last_path, best_path = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    history_path = out / "history.csv"
    if last_path.exists():
        ckpt = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        train_loader.generator.set_state(ckpt["loader_generator"])
        _set_rng_state(ckpt["rng"])
        start_epoch = ckpt["epoch"] + 1
        best_loss, bad_epochs = ckpt["best_loss"], ckpt["bad_epochs"]
        elapsed, best_epoch = ckpt["elapsed"], ckpt["best_epoch"]
        print(f"Resuming from epoch {start_epoch} (best val loss {best_loss:.4f})")
    history = pd.read_csv(history_path) if history_path.exists() else pd.DataFrame()
    if len(history):
        history = history[history["epoch"] < start_epoch]

    print(
        f"{spec.model} | {spec.setup} | seed {spec.seed} | {spec.variant or 'main'} | {dev} | "
        f"{count_parameters(model) / 1e6:.1f}M params | "
        f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val images"
    )
    stopped_early = False
    for epoch in range(start_epoch, max_epochs + 1):
        if bad_epochs >= cfg["patience"]:  # resumed after early stopping was reached
            stopped_early = True
            break
        t0 = time.time()
        train_stats = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion, dev, amp
        )
        probs, labels = predict(model, val_loader, dev, amp)
        val = compute_metrics(probs, labels, full=False)
        seconds = time.time() - t0
        elapsed += seconds
        improved = val["loss"] < best_loss - cfg["min_delta"]
        if improved:
            best_loss, bad_epochs, best_epoch = val["loss"], 0, epoch
            _atomic_save(
                {"state_dict": model.state_dict(), "epoch": epoch, "val_loss": val["loss"]}
                | {"model_name": spec.model, "setup": spec.setup, "weights": weights}
                | {"in_channels": run_config["in_channels"]}
                | {"classes": list(CLASSES)},
                best_path,
            )
        else:
            bad_epochs += 1
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **train_stats,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "seconds": round(seconds, 1),
        }
        history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
        history.to_csv(history_path, index=False)
        _atomic_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "loader_generator": train_loader.generator.get_state(),
                "rng": _rng_state(),
                "epoch": epoch,
                "best_loss": best_loss,
                "bad_epochs": bad_epochs,
                "best_epoch": best_epoch,
                "elapsed": elapsed,
            },
            last_path,
        )
        print(
            f"epoch {epoch:2d} | train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.3f}"
            f" | val loss {val['loss']:.4f} acc {val['accuracy']:.3f} f1 {val['macro_f1']:.3f}"
            f" | {seconds:.0f}s{'  *best*' if improved else ''}"
        )
        if bad_epochs >= cfg["patience"]:
            print(f"Early stopping: no val-loss improvement for {bad_epochs} epochs")
            stopped_early = True
            break

    # Final: evaluate the BEST epoch on validation and record the run.
    best = torch.load(best_path, map_location=dev, weights_only=False)
    model.load_state_dict(best["state_dict"])
    probs, labels = predict(model, val_loader, dev, amp)
    metrics = compute_metrics(probs, labels) | {"best_epoch": best_epoch}
    (out / "val_metrics.json").write_text(json.dumps(metrics, indent=2))
    append_run_row(
        results_csv,
        {
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": spec.model,
            "setup": spec.setup,
            "seed": spec.seed,
            "variant": spec.variant,
            "best_epoch": best_epoch,
            "epochs_run": int(history["epoch"].max()),
            "stopped_early": stopped_early,
            "val_loss": metrics["loss"],
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_roc_auc": metrics["roc_auc_macro"],
            "train_minutes": round(elapsed / 60, 2),
            "limit": limit,
            **run_config["environment"],
            "run_dir": str(out),
        },
    )
    if ckpt_dir != out:
        shutil.copy2(best_path, out / "best.pt")  # one write to Drive per run
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    last_path.unlink(missing_ok=True)
    print(
        f"Finished: best epoch {best_epoch} | val acc {metrics['accuracy']:.3f} "
        f"| macro F1 {metrics['macro_f1']:.3f} | {elapsed / 60:.1f} min"
    )
    return metrics


def main() -> None:
    """Command line: train one run."""
    parser = argparse.ArgumentParser(description="Train one (model, setup, seed) run.")
    parser.add_argument("--model", required=True, choices=list(load_train_config()["models"]))
    parser.add_argument("--setup", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="use only N images per split (smoke test)")
    parser.add_argument("--epochs", type=int, help="override max epochs (smoke test)")
    parser.add_argument("--workers", type=int, help="DataLoader workers")
    parser.add_argument("--device", help="cpu or cuda (default: automatic)")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--out", help="write models/ and results/ here instead of Drive")
    args = parser.parse_args()

    paths = load_paths()
    local_cache = paths["work_root"] / "cache"
    first_part = cache_setups(args.setup)[0]
    cache_root = (
        local_cache if (local_cache / first_part / "train.npy").exists() else paths["cache"]
    )
    models_root = Path(args.out) / "models" if args.out else paths["models"]
    results_csv = (Path(args.out) / "results" if args.out else paths["results"]) / "runs.csv"
    train_run(
        RunSpec(args.model, args.setup, args.seed),
        load_train_config(),
        cache_root,
        models_root,
        results_csv,
        device=args.device,
        limit=args.limit,
        epochs=args.epochs,
        workers=args.workers,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
