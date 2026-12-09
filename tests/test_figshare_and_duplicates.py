"""Reading .mat files and finding duplicates, using tiny fake files (no real data needed)."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from brain_mri_preprocessing import duplicates as dup
from brain_mri_preprocessing import figshare as fs


def write_fake_mat(path: Path, image: np.ndarray, label: int, pid: str) -> None:
    """Write a file with the same HDF5 layout as the real dataset (MATLAB column-first)."""
    with h5py.File(path, "w") as f:
        c = f.create_group("cjdata")
        c["image"] = image.T.astype(np.int16)
        c["label"] = np.array([[float(label)]])
        c["PID"] = np.array([[ord(ch)] for ch in pid], dtype=np.uint16)
        c["tumorMask"] = (image.T > image.mean()).astype(np.uint8)
        c["tumorBorder"] = np.zeros((1, 4))


def test_read_slice_decodes_pid_label_and_orientation(tmp_path: Path) -> None:
    image = np.arange(12, dtype=np.int16).reshape(3, 4)  # not square: catches a missing .T
    write_fake_mat(tmp_path / "1.mat", image, label=2, pid="MR040240B")
    s = fs.read_slice(tmp_path / "1.mat")
    assert s.pid == "MR040240B"
    assert s.class_name == "glioma"
    np.testing.assert_array_equal(s.image, image)


def test_build_index_sorts_numerically(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for i in (1, 2, 10):
        write_fake_mat(tmp_path / f"{i}.mat", rng.integers(0, 3000, (8, 8)), 1, f"P{i}")
    df = fs.build_index(tmp_path)
    assert df["image_id"].tolist() == [1, 2, 10]
    assert {"pid", "label", "height", "max", "p99"} <= set(df.columns)


def test_to_uint8_range() -> None:
    out = dup.to_uint8(np.array([[100, 3000], [1500, 100]], dtype=np.int16))
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255
    assert dup.to_uint8(np.full((4, 4), 7)).max() == 0  # constant image: no division by zero


def test_hamming_matrix() -> None:
    d = dup.hamming_matrix(["0000000000000000", "0000000000000003", "ffffffffffffffff"])
    assert d[0, 1] == 2 and d[0, 2] == 64 and d[1, 1] == 0


def test_duplicates_found(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    a = rng.integers(0, 3000, (64, 64))
    b = rng.integers(0, 3000, (64, 64))
    for i, img in [(1, a), (2, a), (3, b)]:  # 1 and 2 are exact copies
        write_fake_mat(tmp_path / f"{i}.mat", img, 1, f"P{i}")
    hashes = dup.image_hashes(tmp_path, [1, 2, 3])
    assert dup.exact_duplicate_groups(hashes) == [[1, 2]]
    pairs = dup.near_duplicate_pairs(hashes, max_distance=0)
    assert pairs[["image_a", "image_b"]].values.tolist() == [[1, 2]]
    assert isinstance(pairs, pd.DataFrame)
