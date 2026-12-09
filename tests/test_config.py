"""First tests: the package imports and paths.yaml is read correctly."""

from pathlib import Path

import brain_mri_preprocessing
from brain_mri_preprocessing.config import load_paths, make_drive_folders


def test_package_imports() -> None:
    assert brain_mri_preprocessing.__version__


def test_colab_paths() -> None:
    paths = load_paths("colab")
    assert paths["drive_root"] == Path("/content/drive/MyDrive/brain-mri")
    assert paths["splits"] == Path("/content/drive/MyDrive/brain-mri/dataset/splits")


def test_every_environment_has_same_folders() -> None:
    colab, local = load_paths("colab"), load_paths("local")
    assert colab.keys() == local.keys()


def test_make_drive_folders_creates_tree(tmp_path: Path) -> None:
    paths = {k: tmp_path / v.relative_to(v.anchor) for k, v in load_paths("colab").items()}
    make_drive_folders(paths)
    make_drive_folders(paths)  # running twice must not fail
    assert all(p.is_dir() for p in paths.values())
