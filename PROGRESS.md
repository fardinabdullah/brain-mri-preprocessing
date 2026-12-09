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
