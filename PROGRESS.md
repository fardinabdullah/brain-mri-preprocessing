# PROGRESS.md — What has been done

One short entry per phase: date, what was done, key results, open questions.

---

## Phase 0 — Project and GitHub setup (2026-12-09) ✅
**Done**
- Public repo `fardinabdullah/brain-mri-preprocessing`; package `brain_mri_preprocessing` (src layout).
- `.venv` with Python 3.12 (matches Colab) via uv; CPU PyTorch 2.15 on the laptop.
- Pinned requirements: `requirements.txt` (training, torch excluded because Colab
  provides a CUDA build; torch version will be logged per run), `requirements-app.txt`
  (CPU-only torch for the website), `requirements-dev.txt` (ruff, pytest, pre-commit,
  nbstripout). Edit the `.in` files and re-compile with `uv pip compile`.
- pre-commit: ruff, nbstripout, whitespace, YAML check, 1 MB file-size guard.
- GitHub Actions CI (ruff + pytest) green on the first push. 4 tests pass.
- `.gitignore` (data, caches, weights, secrets), `.gitattributes` (LF endings), MIT licence.
- `configs/paths.yaml` (Colab: `/content/drive/MyDrive/brain-mri`, local: `H:/My Drive/brain-mri`).
- Drive folder tree created with `python -m brain_mri_preprocessing.config local`.
- GitHub Issues #1–#13, one per phase.

**Notes / open questions**
- Drive has about 10 GB free, not 15 GB (5.1 GB already used by other files).
  Keep the project well under that; check before building caches in Phase 3.
- Colab's Python version should be confirmed (`!python --version`) on the first Colab run.
- Teammates' names still need to be added to the README credit.

## Phase 1 — Demo website with a placeholder model (2026-12-09) ✅
**Done**
- `src/brain_mri_preprocessing/predictor.py`: one interface `Predictor.predict(image) -> Prediction`
  (class probabilities + heatmap in [0, 1], same size as the input). `DummyPredictor` returns
  fixed fake results (glioma 62 %, meningioma 28 %, pituitary 10 %) and a centred blob heatmap.
  `overlay_heatmap()` blends a JET-coloured heatmap over the slice.
- `app/app.py` (Gradio 6.33): tabs Demo / How it works / Results / About; upload or click an
  example; predicted class, confidence bars (`gr.Label`), heatmap overlay; disclaimer
  "Research demo only. Not a medical device." on every page; banner saying the model is a
  placeholder. Soft theme; columns stack on mobile (checked at 375 px, no sideways scroll).
- 3 synthetic example images (Shepp–Logan phantom + bright disc) in `app/examples/`.
- `requirements-app.txt` now compiled with `-c requirements.txt`, so shared packages have the
  same versions; CI installs all three files and runs the app tests too. 19 tests pass.
- Tagged `v0.1`.

**Open questions**
- Replace the synthetic examples with real slices in Phase 2 (check the Figshare licence first;
  CC BY 4.0 would require attribution in the app).

## Phase 2 — Dataset download and audit (2026-12-09) ✅
**Done**
- Downloaded Figshare v8 (Jun Cheng, CC BY 4.0): 4 zips + `cvind.mat` + README, 880 MB.
  All MD5s match. Originals in Drive `dataset/raw/`; unzipped `.mat` files only on the
  local work disk (`G:/brain_mri_data/raw_mat`, `/content/brain_mri_data` on Colab).
- New modules: `figshare.py` (checksums, unzip, read `.mat` via h5py, index),
  `duplicates.py` (MD5 + pHash, Hamming distances), `splits.py` (grouping, split, folds,
  overlap check), `audit.py` (whole pipeline: `python -m brain_mri_preprocessing.audit`),
  `plots.py` (figure style, PNG + PDF). `configs/split.yaml` holds the split settings.
- Drive `dataset/splits/`: `split.csv`, `folds.csv`, `near_duplicates.csv`, `hashes.csv`.
- `notebooks/01_data_audit.ipynb` (runs in ~20 s on the laptop) and `docs/data_audit.md`.
- 36 tests pass (+1 that checks the real split when Drive is available).

**Key results**
- 3064 images, 233 patient IDs, 708 / 1426 / 930 (meningioma / glioma / pituitary) — matches README.
- **18 ID families** (e.g. `MR040240`, `MR040240B`, ...) are very likely the same person:
  grouped by base ID → **209 patient groups**. The authors' `cvind.mat` folds split 16 of
  these 18 families across folds (possible leakage in papers that use them).
- No exact duplicates; no cross-patient near-duplicates (closest cross-patient pairs are
  different people in the same view; max pixel correlation 0.91 vs 0.97 within patients).
- Split (seed 42, patient-level, stratified): train 2115 (69.0 %), val 451 (14.7 %),
  test 498 (16.3 %); class mix similar in all three.
- Intensities: int16, max 238–12 728 → per-image scaling needed. 15 images are 256 × 256.
- Mixed axial / sagittal / coronal views (possible confounder; noted for the paper).

**Open questions**
- Phase 3: per-image min-max or percentile scaling (e.g. 0.5–99.5 %)?
- Demo examples are still synthetic phantoms; real slices (with CC BY attribution) can
  replace them when we touch the app again.

## Phase 3 — Filters, visualisation and cache (2026-12-09) ✅
**Done**
- Decisions: per-image scaling min -> 0, **99.5th percentile -> 1** (top 0.5 % clipped), done on
  the full slice, then resize to 256 × 256 (`configs/preprocess.yaml`).
- `filters.py`: one interface (float [0, 1] -> float32 [0, 1], same shape). 13 single setups:
  raw; gamma 0.5 / 0.7 / 1.5; log; global HE; CLAHE clip 2 & 4 × grid 8 & 16; Sobel, Prewitt,
  Laplacian (edge maps scaled per image, 99.5th percentile -> 1). Chains
  (`chain_a__b`) and stacks (`stack_a__b__c`, H × W × C) work from the same names.
- Log transform fixed: out = log(1 + 255x) / log(256). Tests prove it brightens dark areas,
  keeps 0 -> 0 and 1 -> 1, and never darkens (mean 0.18 -> 0.43 on a real slice).
- `cache.py`: reads each slice once, writes all setups as uint8 `.npy` (memory-mapped, low RAM),
  labels in CLASSES order (glioma 0, meningioma 1, pituitary 2), image ids, `meta.json`
  (settings + git commit `351973b`). Built on the laptop in 105 s, copied to Drive.
- Cache size: 13 × 200.9 MB = **2.61 GB**; Drive project folder 3.50 GB. Cached images equal
  fresh filtering exactly (checked in notebook 02).
- `notebooks/02_filters_visualisation.ipynb`: grid of all filters on one training slice per class,
  before/after with histograms per group, a chain and a stack example. Figures in Drive
  `figures/` (PNG + PDF); grid and brightness figure in `docs/figures/`.
- 92 tests pass.

**Observations (watch in later phases)**
- Global HE turns the noisy black background grey/grainy.
- log and gamma 0.5 reveal the faint edge of the scanner's image area (a possible shortcut
  feature); check with Grad-CAM in Phase 10.
- A slip I caught: one hand-picked example (#2020) was a test image; it was only used to eyeball
  that filters work, no choice depended on it. The notebook now asserts its examples are from
  train (glioma #2586, meningioma #12, pituitary #1587).
- `git_commit()` now ignores untracked files (an untracked notebook had marked the caches
  "-dirty"; code was verified identical to `351973b` and the meta files corrected).

**Open questions for Phase 4**
- Models, input size, epochs, optimiser: to decide together (Colab limits).

## Phase 4 — Training pipeline (2026-12-09) ✅
**Decisions**
- Models: ResNet50, DenseNet121, EfficientNet-B0, **Swin-Tiny** (real transformer, instead of
  ConvNeXt-Tiny which is a CNN). ImageNet weights fixed in `configs/train.yaml`.
- Free Colab (T4). Same settings for all: 224 crop from the 256 cache, batch 32, AdamW
  (wd 0.05), lr 3e-4 (CNNs) / 1e-4 (Swin), 2 warm-up epochs + cosine, max 40 epochs, early stop
  after 8 epochs without val-loss improvement, mixed precision. Augmentation: random crop,
  h-flip, ±10° rotation. Plain cross-entropy (macro F1 reported because classes are unbalanced).

**Done**
- `data.py`: cached dataset; single filters copied to 3 channels, stacks give one channel per
  filter; train/val transforms with ImageNet normalisation; test split locked
  (`allow_test=True` only in Phase 9); `copy_cache_locally` copies train/val only.
- `models.py`: 4 timm models; N-channel first layer initialised from the average of the RGB
  weights × 3/N.
- `evaluate.py`: loss, accuracy, macro F1, per-class P/R/F1, macro ROC-AUC, confusion matrix.
- `train.py`: one run per (model, setup, seed); `last.pt` every epoch (atomic save, includes
  optimiser/scheduler/scaler/RNG states) → automatic resume; `best.pt` by val loss; early
  stopping; `config.yaml` (settings + git commit + versions + GPU), `history.csv`,
  `val_metrics.json`, one row in `results/runs.csv`; finished runs are skipped.
- `notebooks/03_train_colab.ipynb` (GPU check, RUNS list, cache copy, train, curves,
  "PASTE THIS TO CLAUDE" block) + Colab badge in README. Setup cells warn when Colab needs a
  restart after installing pinned packages.
- Tests: data, models (all 4, 3 and 5 channels), metrics, schedule, and a simulated
  disconnect that must resume at epoch 2. Bug found by tests: `best.pt` stored the model name
  over the weights (fixed: keys `state_dict` / `model_name`).
- Laptop smoke test (CPU, real cache): all 4 models run (~30 s/epoch on 50 images).
  First version used the first 50 images = one class only (val acc 100 % / 0 %: a
  warning sign); `--limit` now takes evenly spread images. EfficientNet-B0, 60 images,
  2 epochs: val macro F1 0.54, ROC-AUC 0.75 (plausible).

**Watch in Phase 5**
- Drive storage: `last.pt` (weights + AdamW state, ~280 MB for ResNet50/Swin) is rewritten
  every epoch. Overwritten/deleted Drive files may stay in Drive's version history or trash
  and count against the 15 GB. Check Drive usage after the first runs; empty the trash if needed.
- Expected time per run on a T4: ~5–15 min. Record real times to plan Colab sessions.


## 2026-12-11 — Phase 5: Baselines (Colab)

**Done**
- Ran `phase5_baselines` on a Colab T4 (commit 225c23f; torch 2.14.1+cu130, timm 1.0.32).
- Fix on the way: the Colab setup cell installed the full pinned `requirements.txt`, which
  replaced Colab's pandas/NumPy, so a restart was needed (otherwise `ModuleNotFoundError`).
  Now Colab installs only `requirements-colab.txt` (timm, grad-cam, imagehash) and imports
  the package from `src/`. No restart. Every run logs numpy/pandas/python versions too.

**Results (validation, raw images, seed 0)**

| model | val acc | macro F1 | ROC-AUC | val loss | best / run epochs | minutes |
|---|---|---|---|---|---|---|
| swin_tiny | 0.956 | 0.943 | 0.991 | 0.160 | 3 / 11 | 2.95 |
| densenet121 | 0.953 | 0.942 | 0.990 | 0.142 | 5 / 13 | 3.54 |
| resnet50 | 0.953 | 0.941 | 0.973 | 0.215 | 3 / 11 | 2.18 |
| efficientnet_b0 | 0.949 | 0.935 | 0.970 | 0.604 | 20 / 28 | 5.51 |

- `warning_flags`: none. Accuracy ~95 %, below the 98–99 % often reported with image-level
  splits, which fits a leak-free patient-level split.
- The 4 models are within 0.7 points of each other (≈ 3 val images out of 451): no real
  difference yet with one seed.
- Main error for every model: **meningioma → pituitary** (11–18 of 106 meningioma images).
  Glioma recall 0.99–1.00, pituitary 0.94–1.00, meningioma 0.78–0.88.
- Time: 11–16 s per epoch, 2–6 min per run (faster than the 5–15 min estimate).
  Remaining Phases 6–9 ≈ 104 runs ≈ 6.4 GPU hours.
- Drive: 4 × `best.pt` = 249 MB; project folder 3.5 GB. But Drive free space fell from
  6.7 to 5.8 GB, more than the new files: deleted `last.pt` files are probably in Drive's
  trash, which counts against the quota.

**Open questions**
- EfficientNet-B0's val loss (0.60) is high for 95 % accuracy: some confident mistakes
  (train accuracy reached 1.00). Check per-image predictions before trusting its loss.
- ResNet50/DenseNet/Swin are best at epoch 3–5, then overfit. Fine for now (best.pt is
  kept), but a lower learning rate or stronger augmentation could help; decide before Phase 6.
- Val has only 30 patient groups: the 18 meningioma → pituitary errors may come from 1–2
  patients. Check per-patient errors in `04_results_analysis.ipynb`.
- Empty Drive trash after each Colab session (the user does this).


## 2026-12-11 — Phase 5b: Fixing overfitting (Colab)

**Why**: Phase 5 curves showed overfitting: train loss → ~0 while val loss doubled after
epoch 3–5 (ResNet50 0.21 → 0.42); EfficientNet-B0's val loss stayed ~0.6 at 95 % accuracy
(mistakes made with ~100 % confidence). Accuracy itself barely moved: the models became
over-confident rather than worse.

**Method**: ablation, one change at a time vs the Phase 5 settings ("base"), ResNet50 +
EfficientNet-B0, raw, seed 0 (`phase5b_overfitting`, 14 runs). Selection rule fixed before
the runs: lowest val loss averaged over both models; differences < ~0.03 count as noise;
ties → simpler setting. Phase 5 runs moved to `models/tuning/base/`; tuning rows are in
`results/tuning_runs.csv`.

| variant | val loss EffNet | val loss ResNet | mean | macro F1 (mean) |
|---|---|---|---|---|
| **smooth** (label smoothing 0.1) | 0.274 | 0.190 | **0.232** | 0.935 |
| combined (smooth+augment+dropout, 20 ep) | 0.288 | 0.196 | 0.242 | 0.936 |
| batch16 | 0.581 | 0.136 | 0.358 | 0.938 |
| base (Phase 5) | 0.604 | 0.215 | 0.410 | 0.938 |
| short (15 epochs) | 0.620 | 0.219 | 0.420 | 0.930 |
| lr_low (1e-4) | 0.627 | 0.222 | 0.424 | 0.934 |
| dropout 0.3 + drop-path 0.1 | 0.637 | 0.224 | 0.430 | 0.928 |
| augment (zoom, 15°, intensity) | 0.687 | 0.286 | 0.487 | 0.928 |

**Findings**
- The cause was **over-confidence**; label smoothing is the only single change that fixed it
  for both models. ResNet50's val-loss rise after the best epoch: 0.21 → 0.01 (stable curves).
- `combined` is no better than smoothing alone → keep the simpler setting.
- batch16 helped ResNet50 (0.136) but not EfficientNet, and its ResNet curve was unstable
  (val loss rose 0.29 after the best epoch): not chosen.
- Augmentation, dropout, lower LR and a shorter schedule did not help on their own.
- **Honest caveat**: accuracy / macro F1 did not change (all within ~1 point = noise). Label
  smoothing lowers log loss partly by design (it caps confidence). It makes the models
  better calibrated and model selection by val loss more reliable, not more accurate.

**Decision**: `label_smoothing: 0.1` in `configs/train.yaml`; everything else unchanged.
The 4 raw baselines are re-run with it as the first runs of Phase 6.
