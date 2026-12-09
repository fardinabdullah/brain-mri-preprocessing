"""Find exact and near-duplicate images with checksums and perceptual hashing.

A perceptual hash (pHash) is a 64-bit fingerprint of an image's overall
light/dark pattern. Similar-looking images have fingerprints that differ in
only a few bits (small Hamming distance).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from brain_mri_preprocessing.figshare import read_slice

HASH_SIZE = 256  # images are resized to this before hashing


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Min-max scale one image to 0-255 uint8 (per image, like the dataset README)."""
    img = image.astype(np.float32)
    lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        return np.zeros(img.shape, dtype=np.uint8)
    return ((img - lo) / (hi - lo) * 255).round().astype(np.uint8)


def image_hashes(mat_dir: Path, image_ids: list[int]) -> pd.DataFrame:
    """For each image: MD5 of the raw pixels (exact copies) and a 64-bit pHash."""
    rows = []
    for image_id in image_ids:
        image = read_slice(Path(mat_dir) / f"{image_id}.mat").image
        small = cv2.resize(to_uint8(image), (HASH_SIZE, HASH_SIZE), interpolation=cv2.INTER_AREA)
        phash = imagehash.phash(Image.fromarray(small))
        rows.append(
            {
                "image_id": image_id,
                "pixel_md5": hashlib.md5(np.ascontiguousarray(image).tobytes()).hexdigest(),
                "phash": str(phash),
            }
        )
    return pd.DataFrame(rows)


def hamming_matrix(hex_hashes: list[str]) -> np.ndarray:
    """All-pairs Hamming distance between 64-bit hex hashes (uint8 matrix)."""
    values = np.array([int(h, 16) for h in hex_hashes], dtype=np.uint64)
    return np.bitwise_count(values[:, None] ^ values[None, :]).astype(np.uint8)


def near_duplicate_pairs(hashes: pd.DataFrame, max_distance: int) -> pd.DataFrame:
    """Pairs of images (a < b) whose pHash distance is <= ``max_distance``."""
    dist = hamming_matrix(hashes["phash"].tolist())
    a, b = np.nonzero(np.triu(dist <= max_distance, k=1))
    ids = hashes["image_id"].to_numpy()
    return pd.DataFrame({"image_a": ids[a], "image_b": ids[b], "distance": dist[a, b]})


def exact_duplicate_groups(hashes: pd.DataFrame) -> list[list[int]]:
    """Groups of images whose raw pixels are byte-for-byte identical."""
    groups = hashes.groupby("pixel_md5")["image_id"].apply(list)
    return [sorted(g) for g in groups if len(g) > 1]
