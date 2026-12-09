"""Read the Figshare brain tumour dataset (Jun Cheng et al., CC BY 4.0).

Source: https://doi.org/10.6084/m9.figshare.1512427 (version 8).
Each .mat file (MATLAB v7.3 = HDF5) holds one slice in the struct ``cjdata``:
label (1 meningioma, 2 glioma, 3 pituitary), PID, image (int16),
tumorBorder and tumorMask.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

LABEL_NAMES: dict[int, str] = {1: "meningioma", 2: "glioma", 3: "pituitary"}

# Original files and their MD5 checksums, as published by Figshare.
FILES: dict[str, str] = {
    "brainTumorDataPublic_1-766.zip": "74b949ad33f042e6e103523091cd1428",
    "brainTumorDataPublic_767-1532.zip": "7e8a875500d2c8a346f270538e29890e",
    "brainTumorDataPublic_1533-2298.zip": "8227bf6080cb71f15a88be8d25c79ae7",
    "brainTumorDataPublic_2299-3064.zip": "b378a80d6174e5317d59eb28430c6652",
    "cvind.mat": "5ea82eb3212c9fcb84290ccf0beb486d",
}
N_IMAGES = 3064


@dataclass(frozen=True)
class Slice:
    """One MRI slice from the dataset."""

    image: np.ndarray  # 2-D, original intensities (int16)
    label: int  # 1, 2 or 3
    pid: str  # patient ID
    mask: np.ndarray  # 2-D uint8, 1 = tumour

    @property
    def class_name(self) -> str:
        """Class name, e.g. 'glioma'."""
        return LABEL_NAMES[self.label]


def md5sum(path: Path, chunk_size: int = 1 << 20) -> str:
    """MD5 checksum of a file (to check a download is complete and unchanged)."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_files(raw_dir: Path) -> None:
    """Raise an error if any original file is missing or has the wrong checksum."""
    for name, expected in FILES.items():
        path = Path(raw_dir) / name
        if not path.exists():
            raise FileNotFoundError(path)
        if md5sum(path) != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def extract_zips(raw_dir: Path, out_dir: Path) -> int:
    """Unzip the .mat files from the 4 original zips into ``out_dir``.

    Only plain ``<number>.mat`` names are extracted (safe against odd paths).
    Files that already exist are skipped. Returns the number of .mat files in out_dir.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not name.endswith(".zip"):
            continue
        with zipfile.ZipFile(Path(raw_dir) / name) as zf:
            for member in zf.namelist():
                base = Path(member).name
                if base.endswith(".mat") and base[:-4].isdigit():
                    target = out_dir / base
                    if not target.exists():
                        target.write_bytes(zf.read(member))
    return len(list(out_dir.glob("*.mat")))


def read_slice(path: Path) -> Slice:
    """Read one .mat file. MATLAB stores arrays column-first, so images are transposed."""
    with h5py.File(path, "r") as f:
        c = f["cjdata"]
        pid = "".join(chr(int(x)) for x in c["PID"][()].ravel()).strip()
        return Slice(
            image=c["image"][()].T,
            label=int(c["label"][()].ravel()[0]),
            pid=pid,
            mask=c["tumorMask"][()].T.astype(np.uint8),
        )


def build_index(mat_dir: Path) -> pd.DataFrame:
    """One row per image: id, file, label, patient, size, intensity stats, tumour area.

    Rows are sorted by image_id (the number in the file name).
    """
    rows = []
    for path in sorted(Path(mat_dir).glob("*.mat"), key=lambda p: int(p.stem)):
        s = read_slice(path)
        img = s.image.astype(np.float32)
        rows.append(
            {
                "image_id": int(path.stem),
                "file": path.name,
                "label": s.label,
                "class_name": s.class_name,
                "pid": s.pid,
                "height": img.shape[0],
                "width": img.shape[1],
                "dtype": str(s.image.dtype),
                "min": float(img.min()),
                "max": float(img.max()),
                "mean": float(img.mean()),
                "p1": float(np.percentile(img, 1)),
                "p99": float(np.percentile(img, 99)),
                "tumour_frac": float(s.mask.mean()),
            }
        )
    return pd.DataFrame(rows)


def read_cv_folds(cvind_path: Path) -> np.ndarray:
    """The authors' 5-fold indices from cvind.mat: fold number (1-5) per image, in image order."""
    with h5py.File(cvind_path, "r") as f:
        key = next(iter(f.keys()))
        return np.asarray(f[key][()]).ravel().astype(int)
