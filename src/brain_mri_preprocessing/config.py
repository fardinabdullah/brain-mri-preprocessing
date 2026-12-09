"""Load project paths from configs/paths.yaml for Colab or the laptop."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PATHS_FILE = REPO_ROOT / "configs" / "paths.yaml"


def git_commit() -> str:
    """Current git commit hash (+ "-dirty" if tracked files have uncommitted changes)."""
    try:
        run = {"cwd": REPO_ROOT, "capture_output": True, "text": True, "check": True}
        commit = subprocess.run(["git", "rev-parse", "HEAD"], **run).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], **run
        ).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def in_colab() -> bool:
    """Return True when running inside Google Colab."""
    return "google.colab" in sys.modules


def load_paths(env: str | None = None, paths_file: Path = PATHS_FILE) -> dict[str, Path]:
    """Return the Drive and work folders for one environment ("colab" or "local").

    If ``env`` is None, it is detected automatically.
    """
    if env is None:
        env = "colab" if in_colab() else "local"
    with open(paths_file, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    drive_root = Path(config[env]["drive_root"])
    work_root = Path(config[env]["work_root"])
    paths = {"drive_root": drive_root, "work_root": work_root}
    paths |= {name: drive_root / sub for name, sub in config["subfolders"].items()}
    paths |= {name: work_root / sub for name, sub in config["work_subfolders"].items()}
    return paths


def make_drive_folders(paths: dict[str, Path]) -> list[Path]:
    """Create every project folder (Drive and work disk) if it does not exist yet.

    Safe to run many times: existing folders and files are never touched.
    Returns the list of folders.
    """
    folders = sorted(set(paths.values()))
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    return folders


if __name__ == "__main__":
    # Usage: python -m brain_mri_preprocessing.config [colab|local]
    env_arg = sys.argv[1] if len(sys.argv) > 1 else None
    for path in make_drive_folders(load_paths(env_arg)):
        print(f"ok  {path}")
