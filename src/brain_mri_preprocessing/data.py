"""PyTorch dataset that reads the uint8 caches, stacks channels and augments.

Setup -> channels:
    single filter or chain (e.g. "sobel")   -> 1 cached image copied into 3 channels
    stack (e.g. "stack_raw__gamma_0.7__he") -> one channel per filter (3 or more)
Augmentation (train only, same for all channels): random 224 crop, horizontal
flip, small rotation. Validation: centre crop. The test split is refused unless
``allow_test=True`` (only in Phase 9).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def cache_setups(setup: str) -> list[str]:
    """Which cache folders a setup needs: one, or one per stacked channel."""
    if setup.startswith("stack_"):
        return setup.removeprefix("stack_").split("__")
    return [setup]


def num_channels(setup: str) -> int:
    """Model input channels: 3 for a single image (copied), N for an N-filter stack."""
    return len(cache_setups(setup)) if setup.startswith("stack_") else 3


def channel_stats(n_channels: int) -> tuple[list[float], list[float]]:
    """Per-channel mean/std: ImageNet values for 3 channels, else their average for each."""
    if n_channels == 3:
        return list(IMAGENET_MEAN), list(IMAGENET_STD)
    return [float(np.mean(IMAGENET_MEAN))] * n_channels, [float(np.mean(IMAGENET_STD))] * n_channels


def build_transform(train: bool, image_size: int, n_channels: int, aug: dict) -> v2.Compose:
    """Augmentation for training, plain centre crop for evaluation, then normalisation."""
    mean, std = channel_stats(n_channels)
    if train:
        scale = aug.get("crop_scale")  # e.g. [0.7, 1.0]: random zoom; None = plain crop
        crop = (
            v2.RandomResizedCrop(image_size, scale=tuple(scale), ratio=(0.9, 1.1), antialias=True)
            if scale
            else v2.RandomCrop(image_size)
        )
        steps = [
            crop,
            v2.RandomHorizontalFlip(p=aug.get("hflip_p", 0.5)),
            v2.RandomRotation(aug.get("rotation_degrees", 10)),
        ]
        if aug.get("intensity", 0):
            steps.append(RandomIntensity(aug["intensity"]))
    else:
        steps = [v2.CenterCrop(image_size)]
    return v2.Compose([*steps, v2.Normalize(mean, std)])


class RandomIntensity(torch.nn.Module):
    """Random brightness and contrast change by up to ``strength`` (works for any channels).

    Example with strength 0.1: contrast x0.9..1.1 around the image mean, brightness +-0.1.
    """

    def __init__(self, strength: float) -> None:
        super().__init__()
        self.strength = strength

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        s = self.strength
        contrast = 1.0 + (torch.rand(1).item() * 2 - 1) * s
        brightness = (torch.rand(1).item() * 2 - 1) * s
        mean = image.mean()
        return ((image - mean) * contrast + mean + brightness).clamp(0.0, 1.0)


class CachedDataset(Dataset):
    """Images from one or more setup caches, for one split.

    Args:
        cache_root: folder with one subfolder per cached setup.
        setup: single, chain or stack setup name.
        split: "train", "val" (or "test" with allow_test=True).
        transform: applied to a float tensor (C, H, W) in [0, 1].
        limit: use only ``limit`` evenly spread images (smoke tests).
    """

    def __init__(
        self,
        cache_root: Path,
        setup: str,
        split: str,
        transform=None,
        limit: int | None = None,
        allow_test: bool = False,
    ) -> None:
        if split == "test" and not allow_test:
            raise PermissionError("The test split is used only once, in Phase 9.")
        parts = cache_setups(setup)
        arrays, ids = [], None
        for part in parts:
            folder = Path(cache_root) / part
            arrays.append(np.load(folder / f"{split}.npy"))
            part_ids = np.load(folder / f"{split}_ids.npy")
            if ids is not None and not np.array_equal(ids, part_ids):
                raise ValueError(f"Image ids of cache '{part}' do not match the other channels")
            ids = part_ids
            labels = np.load(folder / f"{split}_labels.npy")
        self.images = np.stack(arrays, axis=1)  # (N, C, H, W) uint8
        self.labels = labels.astype(np.int64)
        self.ids = ids
        if limit is not None and limit < len(self.labels):
            # Evenly spread over the split (images are sorted by id, and ids are grouped
            # by class), so a small smoke-test subset still contains every class.
            keep = np.linspace(0, len(self.labels) - 1, limit).round().astype(int)
            self.images, self.labels, self.ids = (
                self.images[keep],
                self.labels[keep],
                self.ids[keep],
            )
        self.repeat = 3 if len(parts) == 1 else 1
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = torch.from_numpy(self.images[index]).float().div_(255.0)
        if self.repeat > 1:
            image = image.repeat(self.repeat, 1, 1)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


def copy_cache_locally(setup: str, drive_cache: Path, local_cache: Path, splits=("train", "val")):
    """Copy the needed cache files from Drive to the fast local disk (Colab), if missing."""
    for part in cache_setups(setup):
        src, dst = Path(drive_cache) / part, Path(local_cache) / part
        dst.mkdir(parents=True, exist_ok=True)
        for split in splits:
            for suffix in (".npy", "_labels.npy", "_ids.npy"):
                name = f"{split}{suffix}"
                if not (dst / name).exists():
                    shutil.copy2(src / name, dst / name)
        if (src / "meta.json").exists():
            shutil.copy2(src / "meta.json", dst / "meta.json")
    return Path(local_cache)


def prepare_local_cache(
    setups: list[str], paths: dict, splits: tuple[str, ...] = ("train", "val")
) -> Path:
    """Build the filtered images for ``setups`` on the local disk, from the raw zips.

    Used on Colab instead of storing every filtered copy on Drive (saves Drive space).
    Only setups that are missing locally are built; the test split is never built here.
    Same code and settings as the laptop cache, so the images are identical.
    """
    import pandas as pd

    from brain_mri_preprocessing.cache import build_caches, load_preprocess_config
    from brain_mri_preprocessing.figshare import extract_zips

    local_cache = Path(paths["work_root"]) / "cache"
    parts = dict.fromkeys(part for s in setups for part in cache_setups(s))
    missing = [
        p for p in parts if not all((local_cache / p / f"{sp}.npy").exists() for sp in splits)
    ]
    if missing:
        cfg = load_preprocess_config()
        split_df = pd.read_csv(paths["splits"] / "split.csv", dtype={"pid": str, "group": str})
        needed = split_df[split_df["split"].isin(splits)]["file"]
        if not all((Path(paths["work_mat"]) / f).exists() for f in needed):
            extract_zips(paths["raw"], paths["work_mat"])
        build_caches(
            missing,
            split_df,
            paths["work_mat"],
            local_cache,
            cfg["image_size"],
            cfg["high_percentile"],
            splits=splits,
        )
    return local_cache
