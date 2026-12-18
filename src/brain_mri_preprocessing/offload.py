"""Move finished model weights (best.pt) from Google Drive to the laptop.

Colab cannot write to the laptop directly; Drive is the bridge. After a Colab session,
Google Drive for Desktop syncs the new run folders to the laptop. This command then
copies every finished run's best.pt to ``work_root/models/...`` (same sub-folders),
checks the copy with a SHA-256 hash, and removes the big file from Drive. A tiny
``best.pt.offloaded`` note stays on Drive with the hash and the laptop path.
The small files (config.yaml, history.csv, val_metrics.json) stay on Drive.

Note: Drive moves removed files to its trash, which still counts against the 15 GB.
Empty the Drive trash after offloading (the user does this).

Run on the laptop:  python -m brain_mri_preprocessing.offload [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from brain_mri_preprocessing.config import load_paths

NOTE = "best.pt.offloaded"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, read in 1 MB pieces."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def finished_weights(drive_models: Path) -> list[Path]:
    """best.pt files of FINISHED runs only (their folder has val_metrics.json)."""
    return sorted(
        p for p in Path(drive_models).rglob("best.pt") if (p.parent / "val_metrics.json").exists()
    )


def offload_weights(drive_models: Path, local_models: Path, dry_run: bool = False) -> list[dict]:
    """Copy each finished best.pt to the laptop, verify it, then remove it from Drive."""
    report = []
    for src in finished_weights(drive_models):
        rel = src.relative_to(drive_models)
        dst = Path(local_models) / rel
        size_mb = src.stat().st_size / 1e6
        if dry_run:
            report.append({"run": str(rel.parent), "mb": round(size_mb, 1), "status": "would move"})
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_hash = sha256(src)
        if not dst.exists() or sha256(dst) != src_hash:
            shutil.copy2(src, dst)
        if sha256(dst) != src_hash:
            report.append(
                {"run": str(rel.parent), "mb": round(size_mb, 1), "status": "COPY FAILED"}
            )
            continue
        (src.parent / NOTE).write_text(f"sha256 {src_hash}\nlaptop {dst}\n", encoding="utf-8")
        src.unlink()
        report.append({"run": str(rel.parent), "mb": round(size_mb, 1), "status": "moved"})
    return report


def weights_path(run_rel: str | Path, paths: dict) -> Path:
    """Where a run's best.pt is now: on Drive, or on the laptop after offloading."""
    on_drive = Path(paths["models"]) / run_rel / "best.pt"
    return on_drive if on_drive.exists() else Path(paths["local_models"]) / run_rel / "best.pt"


def main() -> None:
    """Command line: move finished weights from Drive to the laptop."""
    parser = argparse.ArgumentParser(description="Move finished best.pt files off Drive.")
    parser.add_argument("--dry-run", action="store_true", help="only list what would move")
    args = parser.parse_args()
    paths = load_paths("local")
    report = offload_weights(paths["models"], paths["local_models"], args.dry_run)
    for row in report:
        print(f"{row['status']:12s} {row['mb']:7.1f} MB  {row['run']}")
    moved = sum(r["mb"] for r in report if r["status"] == "moved")
    print(f"{len(report)} runs, {moved:.0f} MB moved to {paths['local_models']}")
    if moved:
        print("Now empty the Google Drive trash to get the space back.")


if __name__ == "__main__":
    main()
