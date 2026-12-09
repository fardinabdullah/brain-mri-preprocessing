"""Phase 2 pipeline: verify, unzip, index, find duplicates, and make the splits.

Run once:  python -m brain_mri_preprocessing.audit
Writes to Drive dataset/splits/: split.csv, folds.csv, near_duplicates.csv, hashes.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from brain_mri_preprocessing import duplicates as dup
from brain_mri_preprocessing import figshare as fs
from brain_mri_preprocessing import splits as sp
from brain_mri_preprocessing.config import REPO_ROOT, load_paths

SPLIT_CONFIG = REPO_ROOT / "configs" / "split.yaml"


def load_split_config(path: Path = SPLIT_CONFIG) -> dict:
    """Read configs/split.yaml."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def linked_patient_pairs(
    index: pd.DataFrame, hashes: pd.DataFrame, max_distance: int
) -> list[tuple[str, str]]:
    """Patient pairs (different base IDs) sharing identical or near-identical images."""
    pid = index.set_index("image_id")["pid"]
    pairs = dup.near_duplicate_pairs(hashes, max_distance)
    links = [(pid[a], pid[b]) for a, b in zip(pairs.image_a, pairs.image_b, strict=True)]
    for group in dup.exact_duplicate_groups(hashes):
        links += [(pid[group[0]], pid[other]) for other in group[1:]]
    return [(a, b) for a, b in links if sp.base_patient_id(a) != sp.base_patient_id(b)]


def build_tables(
    index: pd.DataFrame, hashes: pd.DataFrame, authors_folds, cfg: dict
) -> dict[str, pd.DataFrame]:
    """Create split.csv, folds.csv and near_duplicates.csv tables (pure function, testable)."""
    df = index.copy()
    links = linked_patient_pairs(df, hashes, cfg["merge_max_distance"])
    df["group"] = sp.make_groups(df["pid"], links)
    fr = cfg["fractions"]
    df["split"] = sp.make_split(
        df["label"], df["group"], (fr["train"], fr["val"], fr["test"]), cfg["seed"], cfg["n_chunks"]
    )
    df["fold"] = sp.make_folds(df["label"], df["group"], cfg["n_folds"], cfg["seed"])
    df["authors_fold"] = authors_folds
    sp.check_no_overlap(df["group"], df["split"])
    sp.check_no_overlap(df["group"], df["fold"])

    pairs = dup.near_duplicate_pairs(hashes, cfg["report_max_distance"])
    info = df.set_index("image_id")
    for side in ("a", "b"):
        ids = pairs[f"image_{side}"]
        pairs[f"pid_{side}"] = info.loc[ids, "pid"].to_numpy()
        pairs[f"class_{side}"] = info.loc[ids, "class_name"].to_numpy()
        pairs[f"split_{side}"] = info.loc[ids, "split"].to_numpy()
    pairs["same_group"] = (
        info.loc[pairs.image_a, "group"].to_numpy() == info.loc[pairs.image_b, "group"].to_numpy()
    )
    cols = ["image_id", "file", "label", "class_name", "pid", "group"]
    return {
        "split": df[cols + ["split", "height", "width", "min", "max", "p1", "p99", "tumour_frac"]],
        "folds": df[cols + ["fold", "authors_fold"]],
        "near_duplicates": pairs,
    }


def main() -> None:
    """Run the whole Phase 2 pipeline and save the tables to Drive."""
    paths, cfg = load_paths(), load_split_config()
    print("Checking checksums ...")
    fs.verify_raw_files(paths["raw"])
    print("Unzipping ...", fs.extract_zips(paths["raw"], paths["work_mat"]), ".mat files")
    print("Indexing (about 2 minutes) ...")
    index = fs.build_index(paths["work_mat"])
    print("Hashing (about 1 minute) ...")
    hashes = dup.image_hashes(paths["work_mat"], index["image_id"].tolist())
    folds = fs.read_cv_folds(paths["raw"] / "cvind.mat")
    tables = build_tables(index, hashes, folds, cfg)
    out = paths["splits"]
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    hashes.to_csv(out / "hashes.csv", index=False)
    print(sp.summary(tables["split"]).to_string())
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
