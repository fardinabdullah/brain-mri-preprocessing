"""Patient-level splitting: no patient (group) may ever appear in two splits."""

import numpy as np
import pandas as pd
import pytest

from brain_mri_preprocessing import splits as sp
from brain_mri_preprocessing.config import load_paths


def fake_dataset(n_patients: int = 120, seed: int = 0) -> pd.DataFrame:
    """Patients with 1-30 slices each and one class per patient, like the real data."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_patients):
        label = int(rng.integers(1, 4))
        pid = f"MR{p:06d}" + ("B" if p % 10 == 0 else "")
        for _ in range(int(rng.integers(1, 31))):
            rows.append({"pid": pid, "label": label})
    df = pd.DataFrame(rows)
    df["image_id"] = np.arange(1, len(df) + 1)
    return df


@pytest.mark.parametrize(
    ("pid", "base"),
    [("MR040240B", "MR040240"), ("MR040240", "MR040240"), ("100360", "100360"), ("MR1C", "MR1")],
)
def test_base_patient_id(pid: str, base: str) -> None:
    assert sp.base_patient_id(pid) == base


def test_suffix_ids_become_one_group() -> None:
    groups = sp.make_groups(pd.Series(["MR1", "MR1B", "MR1C", "MR2"]))
    assert groups.tolist() == ["MR1", "MR1", "MR1", "MR2"]


def test_linked_patients_are_merged() -> None:
    pids = pd.Series(["A1", "B2", "C3", "D4"])
    groups = sp.make_groups(pids, [("A1", "C3"), ("C3", "D4")])
    assert groups[0] == groups[2] == groups[3] != groups[1]


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_split_has_no_group_overlap(seed: int) -> None:
    df = fake_dataset(seed=seed)
    groups = sp.make_groups(df["pid"])
    split = sp.make_split(df["label"], groups, seed=seed)
    sp.check_no_overlap(groups, split)
    assert set(split) == set(sp.SPLITS)
    fractions = split.value_counts(normalize=True)
    assert 0.55 < fractions["train"] < 0.85


def test_folds_have_no_group_overlap() -> None:
    df = fake_dataset()
    groups = sp.make_groups(df["pid"])
    folds = sp.make_folds(df["label"], groups, n_folds=5)
    sp.check_no_overlap(groups, folds)
    assert sorted(folds.unique()) == [0, 1, 2, 3, 4]


def test_split_is_reproducible() -> None:
    df = fake_dataset()
    groups = sp.make_groups(df["pid"])
    a = sp.make_split(df["label"], groups, seed=7)
    b = sp.make_split(df["label"], groups, seed=7)
    assert a.equals(b)


def test_check_no_overlap_detects_leak() -> None:
    groups = pd.Series(["p1", "p1", "p2"])
    with pytest.raises(AssertionError):
        sp.check_no_overlap(groups, pd.Series(["train", "test", "val"]))


# ---- The real split in Drive (skipped on CI, where Drive is not available) ----
SPLIT_CSV = load_paths("local")["splits"] / "split.csv"


@pytest.mark.skipif(not SPLIT_CSV.exists(), reason="real split.csv not available")
def test_real_split_has_no_patient_overlap() -> None:
    df = pd.read_csv(SPLIT_CSV, dtype={"pid": str, "group": str})
    assert len(df) == 3064
    assert df["image_id"].is_unique
    sp.check_no_overlap(df["group"], df["split"])
    sp.check_no_overlap(df["pid"], df["split"])  # raw patient IDs too
    for split_name in sp.SPLITS:
        assert df.loc[df.split == split_name, "class_name"].nunique() == 3
