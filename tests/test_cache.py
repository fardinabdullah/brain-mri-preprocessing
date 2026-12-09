"""The cache builder writes the right shapes, labels and ids, using tiny fake .mat files."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from test_figshare_and_duplicates import write_fake_mat

from brain_mri_preprocessing import cache
from brain_mri_preprocessing.filters import get_filter, to_uint8
from brain_mri_preprocessing.preprocess import load_unit_image


def test_build_and_load_cache(tmp_path: Path) -> None:
    mat_dir, cache_root = tmp_path / "mat", tmp_path / "cache"
    mat_dir.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    # Figshare labels: 1 meningioma, 2 glioma, 3 pituitary
    for image_id, (label, name, split) in enumerate(
        [
            (2, "glioma", "train"),
            (1, "meningioma", "train"),
            (3, "pituitary", "train"),
            (1, "meningioma", "val"),
            (2, "glioma", "test"),
            (3, "pituitary", "test"),
        ],
        start=1,
    ):
        write_fake_mat(mat_dir / f"{image_id}.mat", rng.integers(0, 3000, (40, 40)), label, "P")
        rows.append(
            {"image_id": image_id, "file": f"{image_id}.mat", "class_name": name, "split": split}
        )
    split_df = pd.DataFrame(rows).sample(frac=1, random_state=0)  # unsorted on purpose

    cache.build_caches(["raw", "gamma_0.7"], split_df, mat_dir, cache_root, image_size=32)

    images, labels, ids = cache.load_cache(cache_root, "gamma_0.7", "train")
    assert images.shape == (3, 32, 32) and images.dtype == np.uint8
    assert ids.tolist() == [1, 2, 3]  # sorted by image id
    assert labels.tolist() == [0, 1, 2]  # glioma, meningioma, pituitary
    expected = to_uint8(get_filter("gamma_0.7")(load_unit_image(mat_dir / "1.mat", 32)))
    np.testing.assert_array_equal(images[0], expected)
    assert cache.load_cache(cache_root, "raw", "test")[0].shape == (2, 32, 32)

    meta = json.loads((cache_root / "raw" / "meta.json").read_text())
    assert meta["image_size"] == 32
    assert meta["counts"] == {"train": 3, "val": 1, "test": 2}
    assert meta["classes"] == ["glioma", "meningioma", "pituitary"]
