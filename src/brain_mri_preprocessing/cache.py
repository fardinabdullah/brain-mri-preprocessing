"""Build and load the preprocessed caches (one folder per setup).

Order: load raw slice -> scale to [0, 1] (per image) -> resize to 256 -> filter
-> save uint8 .npy. Augmentation happens later, during training.

Layout of dataset/cache/<setup>/:
    train.npy (N, 256, 256) uint8, train_labels.npy, train_ids.npy, (same for val, test)
    meta.json  (settings, counts, git commit)

Run on the laptop:  python -m brain_mri_preprocessing.cache
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.lib.format import open_memmap

from brain_mri_preprocessing.config import REPO_ROOT, git_commit, load_paths
from brain_mri_preprocessing.filters import get_filter, to_uint8
from brain_mri_preprocessing.predictor import CLASSES
from brain_mri_preprocessing.preprocess import load_unit_image
from brain_mri_preprocessing.splits import SPLITS

PREPROCESS_CONFIG = REPO_ROOT / "configs" / "preprocess.yaml"


def load_preprocess_config(path: Path = PREPROCESS_CONFIG) -> dict:
    """Read configs/preprocess.yaml."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def class_index(class_names: pd.Series) -> np.ndarray:
    """Class name -> index in CLASSES (glioma 0, meningioma 1, pituitary 2)."""
    return class_names.map({c: i for i, c in enumerate(CLASSES)}).to_numpy(np.int64)


def build_caches(
    setups: list[str],
    split_df: pd.DataFrame,
    mat_dir: Path,
    cache_root: Path,
    image_size: int = 256,
    high_percentile: float = 99.5,
    splits: tuple[str, ...] = SPLITS,
) -> None:
    """Write every setup's cache. Each raw image is read ONCE and all filters are applied.

    Images are written straight to disk (memory-mapped), so little RAM is needed.
    ``splits``: which splits to build (Colab builds only train and val).
    """
    filters = {s: get_filter(s) for s in setups}
    for split in splits:
        rows = split_df[split_df["split"] == split].sort_values("image_id")
        n = len(rows)
        arrays = {}
        for s in setups:
            (Path(cache_root) / s).mkdir(parents=True, exist_ok=True)
            arrays[s] = open_memmap(
                Path(cache_root) / s / f"{split}.npy", "w+", np.uint8, (n, image_size, image_size)
            )
        for k, file in enumerate(rows["file"]):
            unit = load_unit_image(Path(mat_dir) / file, image_size, high_percentile)
            for s, fn in filters.items():
                arrays[s][k] = to_uint8(fn(unit))
        for s in setups:
            arrays[s].flush()
            del arrays[s]
            np.save(Path(cache_root) / s / f"{split}_labels.npy", class_index(rows["class_name"]))
            np.save(Path(cache_root) / s / f"{split}_ids.npy", rows["image_id"].to_numpy(np.int64))
        print(f"  {split}: {n} images x {len(setups)} setups")
    counts = split_df["split"].value_counts().to_dict()
    for s in setups:
        meta = {
            "setup": s,
            "image_size": image_size,
            "high_percentile": high_percentile,
            "classes": list(CLASSES),
            "counts": {k: int(v) for k, v in counts.items()},
            "git_commit": git_commit(),
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (Path(cache_root) / s / "meta.json").write_text(json.dumps(meta, indent=2))


def load_cache(
    cache_root: Path, setup: str, split: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (images uint8 (N, H, W), labels (N,), image_ids (N,)) for one setup and split."""
    folder = Path(cache_root) / setup
    return (
        np.load(folder / f"{split}.npy"),
        np.load(folder / f"{split}_labels.npy"),
        np.load(folder / f"{split}_ids.npy"),
    )


def folder_size_mb(folder: Path) -> float:
    """Total size of all files in a folder, in MB."""
    return sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file()) / 1e6


def main() -> None:
    """Build the caches on the fast local disk, then copy them to Drive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setups", nargs="*", help="default: all setups in preprocess.yaml")
    parser.add_argument("--no-copy", action="store_true", help="do not copy to Drive")
    args = parser.parse_args()

    paths, cfg = load_paths(), load_preprocess_config()
    setups = args.setups or cfg["setups"]
    split_df = pd.read_csv(paths["splits"] / "split.csv", dtype={"pid": str, "group": str})
    local_root = paths["work_root"] / "cache"
    print(f"Building {len(setups)} setups in {local_root} ...")
    t0 = time.time()
    build_caches(
        setups, split_df, paths["work_mat"], local_root, cfg["image_size"], cfg["high_percentile"]
    )
    print(f"Done in {time.time() - t0:.0f} s")

    total = 0.0
    for s in setups:
        size = folder_size_mb(local_root / s)
        total += size
        print(f"  {s:12s} {size:7.1f} MB")
        if not args.no_copy:
            shutil.copytree(local_root / s, paths["cache"] / s, dirs_exist_ok=True)
    print(f"  {'TOTAL':12s} {total:7.1f} MB" + ("" if args.no_copy else f" -> {paths['cache']}"))


if __name__ == "__main__":
    main()
