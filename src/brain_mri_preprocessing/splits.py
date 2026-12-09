"""Patient-level train/val/test split and 5 cross-validation folds.

Grouping rule (see docs/data_audit.md):
1. Patient IDs that differ only by trailing letters (MR040240, MR040240B, ...)
   are treated as ONE patient (same person, several scan sessions).
2. Patients linked by exact or near-identical images are merged into one group.
No group ever appears in more than one split or fold.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SPLITS = ("train", "val", "test")


def base_patient_id(pid: str) -> str:
    """Remove trailing letters after the digits: 'MR040240B' -> 'MR040240'."""
    return re.sub(r"(?<=\d)[A-Za-z]+$", "", str(pid))


def make_groups(pids: pd.Series, linked_pairs: list[tuple[str, str]] = ()) -> pd.Series:
    """Group ID per image: base patient ID, merged across linked patients (union-find)."""
    base = pids.map(base_patient_id)
    parent = {b: b for b in base.unique()}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in linked_pairs:
        ra, rb = find(base_patient_id(a)), find(base_patient_id(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return base.map(find)


def make_split(
    labels: pd.Series,
    groups: pd.Series,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    n_chunks: int = 20,
) -> pd.Series:
    """Assign 'train'/'val'/'test' per image, patient-level and stratified by class.

    Groups are dealt into ``n_chunks`` stratified chunks (5 % each for 20);
    the first chunks go to test, the next to val, the rest to train.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    chunk = _chunk_ids(labels, groups, n_chunks, seed)
    n_test = round(fractions[2] * n_chunks)
    n_val = round(fractions[1] * n_chunks)
    split = np.where(chunk < n_test, "test", np.where(chunk < n_test + n_val, "val", "train"))
    return pd.Series(split, index=labels.index, name="split")


def make_folds(labels: pd.Series, groups: pd.Series, n_folds: int = 5, seed: int = 42) -> pd.Series:
    """Fold number 0..n_folds-1 per image (patient-level, stratified)."""
    return pd.Series(_chunk_ids(labels, groups, n_folds, seed), index=labels.index, name="fold")


def _chunk_ids(labels: pd.Series, groups: pd.Series, n: int, seed: int) -> np.ndarray:
    """Chunk number per image from StratifiedGroupKFold (each image's test fold)."""
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    out = np.full(len(labels), -1)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(labels)), labels, groups)):
        out[idx] = k
    return out


def check_no_overlap(groups: pd.Series, assignment: pd.Series) -> None:
    """Raise AssertionError if any group appears in more than one split/fold."""
    per_group = pd.DataFrame({"g": groups.values, "a": assignment.values}).groupby("g")["a"]
    leaking = per_group.nunique()
    bad = leaking[leaking > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} groups in several splits, e.g. {list(bad.index[:5])}")


def summary(df: pd.DataFrame, by: str = "split") -> pd.DataFrame:
    """Images, patients and groups per split, plus images per class."""
    counts = df.pivot_table(index=by, columns="class_name", values="image_id", aggfunc="count")
    counts["images"] = df.groupby(by).size()
    counts["patients"] = df.groupby(by)["pid"].nunique()
    counts["groups"] = df.groupby(by)["group"].nunique()
    counts["image_frac"] = (counts["images"] / len(df)).round(3)
    return counts
