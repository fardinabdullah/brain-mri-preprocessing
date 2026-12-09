# Data audit — Figshare brain tumour dataset

*Phase 2, 2026-12-09. Reproduce with `python -m brain_mri_preprocessing.audit`
and `notebooks/01_data_audit.ipynb`.*

## Source and licence
- **Dataset:** "brain tumor dataset", Jun Cheng, Figshare, version 8 (2024-12-21).
  DOI: [10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427)
- **Licence:** CC BY 4.0 (shown on the Figshare page). Use and redistribution are
  allowed with attribution. Cite the dataset and:
  - Cheng J. et al. *Enhanced Performance of Brain Tumor Classification via Tumor
    Region Augmentation and Partition.* PLoS ONE 10(10), 2015.
  - Cheng J. et al. *Retrieval of Brain Tumors by Adaptive Spatial Pooling and
    Fisher Vector Representation.* PLoS ONE 11(6), 2016.
- **Files:** 4 zips (3064 `.mat` files) + `cvind.mat` (authors' 5 folds) + README.
  All MD5 checksums match the values published by Figshare. Originals are kept
  unchanged in Drive `dataset/raw/`.
- **Acquisition (from the README):** T1-weighted contrast-enhanced (Gd-DTPA),
  Nanfang Hospital and Tianjin Medical University General Hospital, 2005–2010;
  512 × 512 pixels of 0.49 × 0.49 mm, slice thickness 6 mm, gap 1 mm.

## File format
MATLAB v7.3 (HDF5), read with `h5py`. Struct `cjdata` with `label`
(1 meningioma, 2 glioma, 3 pituitary), `PID` (stored as character codes),
`image` (int16), `tumorBorder`, `tumorMask`. Arrays are stored column-first,
so images are transposed on reading (`figshare.read_slice`).

## Counts

| Class | Images | Patient IDs | Patient groups* |
|---|---:|---:|---:|
| Glioma | 1426 | 89 | 65 |
| Meningioma | 708 | 82 | 82 |
| Pituitary | 930 | 62 | 62 |
| **Total** | **3064** | **233** | **209** |

\*after merging ID families (see below). Matches the README exactly.
No patient has images from more than one class. Slices per patient ID: 1–38
(median 13).

## Image sizes and intensities
- 3049 images are 512 × 512, **15 are 256 × 256** → resize everything (Phase 3).
- Pixel type int16. Minimum is 0 everywhere. **Maximum ranges from 238 to 12 728**
  (median 2950), so brightness scales are very different between images.
  → Every image must be scaled to [0, 1] **per image** before any filter.
  (Percentile scaling, e.g. 0.5–99.5 %, is more robust to a few very bright
  pixels than plain min-max; decided in Phase 3.)
- Every image has a non-empty tumour mask (tumour area 0.1–9.7 % of the slice).

## Finding 1: one patient, several IDs (important)
18 base IDs appear with letter suffixes, e.g. `MR040240`, `MR040240B`,
`MR040240C`, `MR040240D` (42 IDs in total, all glioma). These are most likely
the **same person scanned in several sessions**. Treating them as different
patients would let one person appear in both training and test data (leakage).

**Decision:** group by base ID (trailing letters removed) → **209 patient groups**.

The authors' own 5 folds (`cvind.mat`) put **16 of these 18 families in more
than one fold**. Results that use those folds may therefore be slightly
optimistic. We keep the authors' fold number in `folds.csv` for reference only.

## Finding 2: duplicates
- **Exact duplicates** (identical raw pixels): **none**.
- **Near duplicates** (pHash on 256 × 256, 64-bit):
  - Within the same patient, many close pairs (neighbouring slices).
  - Between different patients: 0 pairs at distance 0, 6 at ≤ 2, 72 at ≤ 4.
    Visual checks showed these are **different people** in the same view
    (sagittal/axial at a similar height), not copies.
  - Stricter check: pixel correlation (128 × 128) of all 2379 cross-patient
    pairs with distance ≤ 8 — maximum r = 0.91, none above 0.95. Neighbouring
    slices of the same patient reach r = 0.97.
- **Decision:** patients with identical pixels or identical pHash (distance 0)
  would be merged into one group. On this dataset this merges nothing.
  All pairs with distance ≤ 4 are listed in `near_duplicates.csv`.

## Split (`dataset/splits/split.csv`)
Patient-level, stratified by class with `StratifiedGroupKFold` (seed 42):
groups are dealt into 20 chunks of ~5 %; 3 chunks → test, 3 → val, 14 → train.
Settings in `configs/split.yaml`.

| Split | Images | Fraction | Patient IDs | Groups | Glioma | Meningioma | Pituitary |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 2115 | 69.0 % | 165 | 154 | 964 | 497 | 654 |
| val | 451 | 14.7 % | 36 | 30 | 207 | 106 | 138 |
| test | 498 | 16.3 % | 32 | 25 | 255 | 105 | 138 |

Fractions are not exactly 70/15/15 because whole patients (up to 97 slices
per group) move together. No group or patient ID appears in two splits
(checked in code and by `tests/test_splits.py`).

## Folds (`dataset/splits/folds.csv`)
5 patient-level stratified folds over all 3064 images (seed 42), ~613 images
each, for the optional robustness check in Phase 9. Column `authors_fold`
holds the original `cvind.mat` fold for comparison only.

## Finding 3: three view directions
The slices are axial, sagittal and coronal, mixed (see
`docs/figures/audit_examples_per_class.png`). The view is not recorded in the
files. If the view mix differs between classes, a model could partly learn
"which view" instead of "which tumour". This is a known limitation to mention
in the paper; Grad-CAM in Phase 10 can show whether the model looks at the tumour.

![Examples per class](figures/audit_examples_per_class.png)

## Consequences for later phases
1. Scale each image to [0, 1] on its own; resize the 15 small images.
2. Use `group`, not `pid`, whenever patients must be kept apart.
3. The test split is not used until Phase 9.
4. The demo may show real dataset slices (CC BY 4.0) with attribution.
