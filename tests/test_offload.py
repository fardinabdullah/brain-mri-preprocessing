"""Moving finished weights from Drive to the laptop."""

from pathlib import Path

from brain_mri_preprocessing import offload


def make_run(root: Path, rel: str, finished: bool, data: bytes = b"weights") -> Path:
    folder = root / rel
    folder.mkdir(parents=True)
    (folder / "best.pt").write_bytes(data)
    (folder / "history.csv").write_text("epoch\n1\n")
    if finished:
        (folder / "val_metrics.json").write_text("{}")
    return folder


def test_only_finished_weights_are_moved_and_verified(tmp_path: Path) -> None:
    drive, laptop = tmp_path / "drive", tmp_path / "laptop"
    done = make_run(drive, "resnet50/raw/seed_0", True, b"abc" * 1000)
    running = make_run(drive, "resnet50/sobel/seed_0", False)

    report = offload.offload_weights(drive, laptop)

    assert [r["status"] for r in report] == ["moved"]
    assert (laptop / "resnet50/raw/seed_0/best.pt").read_bytes() == b"abc" * 1000
    assert not (done / "best.pt").exists() and (done / offload.NOTE).exists()
    assert (done / "history.csv").exists()  # small files stay on Drive
    assert (running / "best.pt").exists()  # unfinished runs are not touched
    paths = {"models": drive, "local_models": laptop}
    assert offload.weights_path("resnet50/raw/seed_0", paths).parent.parent.parent.parent == laptop
    assert offload.offload_weights(drive, laptop) == []  # nothing left to move


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    drive = tmp_path / "drive"
    run = make_run(drive, "swin_tiny/raw/seed_0", True)
    report = offload.offload_weights(drive, tmp_path / "laptop", dry_run=True)
    assert report[0]["status"] == "would move" and (run / "best.pt").exists()
    assert not (tmp_path / "laptop").exists()
