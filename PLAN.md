# PLAN.md — Step-by-step plan

Work on one phase at a time. Tick boxes as they are done. At the end of each
phase: update `PROGRESS.md`, commit, push, and stop until I say OK.

---

## Phase 0 — Project and GitHub setup (laptop)
- [x] Suggest 2–3 professional repo names and let me choose.
- [x] Explain the folder structure from `CLAUDE.md`, then create it.
- [x] Virtual environment, `pyproject.toml`, pinned `requirements.txt`, and
      `requirements-app.txt` (CPU-only PyTorch for the website).
- [x] `.gitignore` (data, cache, checkpoints, .env), MIT `LICENSE`, empty `PROGRESS.md`.
- [x] pre-commit with ruff and nbstripout. A first tiny test so `pytest` runs.
- [x] GitHub Actions CI: ruff + pytest on every push.
- [x] Teach me the basic Git workflow. Create the public GitHub repo, first
      commit and push. Create one GitHub Issue per phase of this plan.
- [x] `configs/paths.yaml` with the Colab path and my local Drive path.
- [x] Create the empty Google Drive folder structure (or tell me how).

## Phase 1 — Demo website first, with a placeholder model (laptop)
Goal: the website works from day one; later we only swap in the real model.
- [x] Explain what Gradio is and how a model "plugs into" a website.
- [x] Define ONE predictor interface in `src/<package>/predictor.py`:
      input = MRI image → output = class probabilities + Grad-CAM heatmap.
      A `DummyPredictor` returns fixed fake results for now.
- [x] Gradio app in `app/app.py`:
      - Upload an MRI slice, or click an example image.
      - Show predicted class, a confidence bar chart, and the heatmap overlay.
      - Tabs: "Demo", "How it works", "Results" (filled in later), "About".
      - Disclaimer: research demo, not a medical device.
      - Clean, professional look (Gradio theme) that works on mobile.
- [x] Run it locally and show me how to open it in the browser.
- [x] Tag `v0.1`.

## Phase 2 — Dataset download and audit (laptop)
- [x] Explain the Figshare dataset (Jun Cheng et al.): T1-weighted
      contrast-enhanced slices, 3 classes (meningioma, glioma, pituitary),
      patient IDs included. Check the current download link and licence.
- [x] Load the .mat files (they may need h5py); check labels, image sizes,
      intensity ranges and patient IDs.
- [x] Check exact and near-duplicate images (perceptual hashing).
- [x] Patient-level stratified split (StratifiedGroupKFold or similar) saved
      to `dataset/splits/split.csv`, plus 5 folds in `folds.csv`.
      Add a test proving no patient overlap.
- [x] `notebooks/01_data_audit.ipynb` with class counts, patients per split,
      duplicates, and example images per class.
- [x] Summary report in `docs/data_audit.md`.
- [x] Put the original files in Drive `dataset/raw/` and the splits in `dataset/splits/`.

## Phase 3 — Filters, visualisation and cache (laptop or Colab)
- [x] `src/<package>/filters.py`: one consistent interface; every filter takes
      a float image in [0, 1] and returns a float image in [0, 1].
- [x] Groups:
      - Brightness: gamma (0.5, 0.7, 1.5), log transform
      - Contrast: CLAHE (a few clip limits / tile sizes), global histogram equalisation
      - Edges: Sobel, Prewitt, Laplacian
      - Chains: a list of filters applied in order
      - Stacks: several filtered versions as separate channels
- [x] Log transform must be scaled correctly (work on [0, 1], or use
      c = 255 / log(256) on 0–255). It must brighten dark areas, NOT turn the
      image black. Add a test for this.
- [x] Tests for every filter: output shape, range [0, 1], no NaNs.
- [x] `notebooks/02_filters_visualisation.ipynb`:
      - A grid: the same few slices (one per class) under every filter.
      - Before/after side by side for each filter, with intensity histograms
        underneath, so I can SEE what each filter does.
      - Save figures to Drive `figures/` (PNG + PDF).
- [x] Cache, so Colab does not redo filtering every epoch:
      - Order: load raw → resize to 256×256 → apply filter → save uint8 .npy
        (one file per split) in `dataset/cache/<setup>/`.
      - Cache ONLY raw and single filters now. Chain caches come in Phase 7.
      - Augmentation (random crop to 224, flips, rotation) happens on the fly
        during training, AFTER the cached filter.
      - Show me the size per setup and the total, to watch Drive space.

## Phase 4 — Training pipeline (laptop smoke test, then Colab)
- [x] `data.py` (dataset, augmentation, stacking), `models.py` (4 models,
      ImageNet-pretrained, N-channel first-layer support), `train.py`, `evaluate.py`.
- [x] Models: ResNet50, DenseNet121, EfficientNet-B0, ConvNeXt-Tiny
      (or ViT-B/16 if it fits Colab memory). Ask me before choosing.
      → Chosen: Swin-Tiny (a real transformer) instead of ConvNeXt-Tiny.
- [x] Same settings for all models: input size, augmentation, optimizer,
      scheduler, early stopping on validation loss. Mixed precision on GPU.
- [x] Every epoch: save `last.pt`; resume automatically after a disconnect.
      Keep `best.pt`, delete `last.pt` when the run ends.
- [x] Each run writes its folder `models/<model>/<setup>/seed_<n>/` and one
      row in `results/runs.csv` (config, git commit, seed, metrics, time).
- [x] Smoke test on my laptop CPU with about 50 images and 1 epoch.
- [x] `notebooks/03_train_colab.ipynb`: setup cell, choose model/setup/seed,
      copy data to `/content/`, train, show curves. Add the "Open in Colab"
      badge to the README. Teach me how to run it step by step.

## Phase 5 — Baselines (Colab)
- [x] Train all 4 models on raw images (seed 0). Validation metrics only.
- [x] Tell me how long each took, so we can plan Colab time.

## Phase 5b — Fix overfitting (Colab, added after Phase 5)
- [x] Ablation on ResNet50 + EfficientNet-B0 (raw, seed 0): change ONE setting at a time
      (label smoothing, augmentation, dropout/stochastic depth, lower LR, batch 16,
      shorter schedule), then all regularisers combined (`phase5b_overfitting`).
- [x] Choose the final settings by validation loss; put them in `configs/train.yaml`.
      → Chosen: label smoothing 0.1 (everything else unchanged).
- [ ] Re-run the 4 raw baselines with the final settings (first 4 runs of `phase6_single_filters`).

## Phase 6 — Single filters (Colab)
- [ ] Test every filter with EfficientNet-B0 and ResNet50 only (saves time).
- [ ] Compare how the two models rank the filters (rank correlation).
- [ ] Keep the top 2–3 filters from each group, chosen on validation.
- [ ] In `04_results_analysis.ipynb`: a ranking table, and a before/after
      side-by-side figure of raw vs the winning filters, so the effect is visible.

## Phase 7 — Filter chains (Colab)
- [ ] Chains of the winners (e.g. brightness → contrast, brightness →
      contrast → edges), both orders where it makes sense. About 12 chains max.
- [ ] Create caches only for these chains, then train.
- [ ] Before/after figure: raw vs each chain step by step.

## Phase 8 — Stacked channels (Colab)
- [ ] 3-channel stacks, e.g. [raw, gamma, CLAHE], instead of copying grayscale.
- [ ] More than 3 channels: change the first conv layer, initialise new
      weights from the pretrained ones (e.g. by averaging).
- [ ] Inspect the learned first-layer weights per channel: which filters does
      the model rely on? Make a figure.

## Phase 9 — Final runs and statistics (Colab)
- [ ] All 4 models on the best setups (raw, best single filter, best chain,
      best stack), 3 seeds each.
- [ ] Evaluate ONCE on the test set: accuracy, macro F1, per-class
      precision/recall, ROC-AUC, confusion matrices. Report mean ± std.
- [ ] Statistics: bootstrap confidence intervals and McNemar tests against
      the raw baseline. Say clearly which differences are NOT significant.
- [ ] Optional robustness check with the 5 patient-level folds.

## Phase 10 — Explainability and figures (laptop, using synced results)
- [ ] Grad-CAM for correct and wrong predictions, per setup.
- [ ] Final figures: results table, model-vs-setup heatmap, confusion
      matrices, training curves, before/after of the best setups.
      One consistent style, PNG + PDF.

## Phase 11 — Plug the real model into the website and deploy
- [ ] Explain the options for CPU inference (plain PyTorch vs ONNX) and pick
      the best model that runs fast on CPU.
- [ ] Upload the final weights to the Hugging Face Hub with a model card
      (data, split, metrics, limitations, intended use).
- [ ] Replace `DummyPredictor` with the real predictor that downloads the
      weights from the Hub. Nothing else in the app should need to change.
- [ ] Fill in the "Results" tab with the real figures.
- [ ] Deploy free on Hugging Face Spaces; teach me each step.
- [ ] Test the live demo on phone and laptop.

## Phase 12 — Polish and release
- [ ] README: title and one-line summary, badges (demo, Colab, CI, licence),
      demo GIF, key results table, method diagram, dataset and patient-level
      split, how to reproduce each phase, limitations, credit to the original
      group project and teammates, note that it was built with AI assistance.
- [ ] `CITATION.cff`, remove unused code, make sure CI is green.
- [ ] `paper/outline.md`: paper structure and the key results to report.
- [ ] Short portfolio text for Fiverr/Upwork describing this project.
- [ ] Tag `v1.0` and create a GitHub Release.
