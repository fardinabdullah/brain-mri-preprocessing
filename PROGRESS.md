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
