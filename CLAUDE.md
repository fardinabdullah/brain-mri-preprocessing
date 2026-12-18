# CLAUDE.md — Brain Tumour MRI Preprocessing Study

Read this file at the start of every session. The step-by-step plan is in
`PLAN.md`, and progress so far is in `PROGRESS.md`.

## Project
"Which image preprocessing helps brain tumour MRI classification? A patient-level
comparison of filters, filter chains and multi-channel filter stacking across
CNN and transformer models."

It is three things at once:
1. A portfolio project for freelance image-classification work, with a live demo website.
2. A publishable research paper.
3. A learning project: I want to understand every part.

It extends an earlier group course project that I led (I built the full pipeline).
That project used the Masoud Nickparvar Kaggle dataset, ResNet50 only, one seed,
an image-level split, and had a bug in the log transform (the image turned almost
black). Its best filter beat the raw baseline by only one test image, which is not
significant. This new version fixes all of that and is my own extended work.
The README must credit the original group project and my teammates.

## About me
- Final-year CSE student in Bangladesh. I know Python, NumPy, Pandas, Matplotlib,
  PyTorch and TensorFlow, and I have trained ResNet/DenseNet/EfficientNet before.
- I have never built a web app around a model, deployed anything, or set up a
  professional ML repository. Teach me these.
- My English is improving, so use simple, clear English.

## How to teach me
- Before each new idea, explain it in a few simple sentences with a small example.
- After each step: show what you built, explain what the code does and why, and
  tell me exactly how to run and check it myself.
- At the end of each phase: a short summary of what I learned and 2–3 quick
  questions to check my understanding.
- If I can do a small part myself, suggest it and help me if I get stuck.

## How we work (very important)
- Follow `PLAN.md` one phase at a time. Work ONLY on the current phase.
- At the end of each phase: tick its boxes in `PLAN.md`, add a short entry to
  `PROGRESS.md` (date, what was done, key results, open questions), commit,
  push, and STOP. Wait for my OK before starting the next phase.
- At the start of a new session: read `CLAUDE.md`, `PLAN.md` and `PROGRESS.md`,
  then tell me in 3–4 lines where we are and what comes next.
- Ask me before big decisions (image size, epochs, which transformer, anything
  Colab limits make unclear). Explain the options simply.
- Tell me honestly if any result looks suspicious (accuracy too high, a filter
  that makes images black, val and test very different). That can mean a bug or leakage.

## Compute setup
- You (Claude Code) run on my laptop. My laptop has NO GPU.
- Code lives in GitHub. Data, weights and results live in Google Drive.
  Never put code in Drive, and never put data or weights in Git.
- Google Drive for Desktop syncs the Drive project folder to my laptop at:
  `H:\My Drive\brain-mri`
  Read results from there to analyse them and make figures.
- All real training runs on Google Colab. You cannot run Colab yourself, so for
  each Colab run tell me exactly which notebook and cells to run, roughly how
  long it should take, and what output to paste back to you.

### Notebooks and Colab
- You write and edit notebooks locally in `notebooks/`, and commit them.
  I open them in Colab directly from GitHub (via the "Open in Colab" badge).
- Code changes are ALWAYS made locally by you, committed and pushed. On Colab
  the notebook runs `git pull`. I never edit code in Colab and push it back.
- Notebooks are thin: setup, calls to functions in `src/`, and visualisation.
  Real logic lives in `src/`, so it is tested and reusable.
- Every notebook starts with one setup cell that detects the environment:
  ```python
  import sys
  IN_COLAB = "google.colab" in sys.modules
  if IN_COLAB:
      from google.colab import drive
      drive.mount("/content/drive")
      # clone or pull the repo, pip install -r requirements.txt
  ```
  Paths come from `configs/paths.yaml` (a Colab path and a local path), so the
  same notebook works on Colab and on my laptop. This Colab-specific import is
  fine to commit, because it only runs on Colab.
- Notebook outputs are stripped before commit (nbstripout via pre-commit), so
  the repo stays small and clean. Important figures are saved as files in
  Drive `figures/` and copied into `docs/figures/` for the README.
- The repo is public (it is a portfolio project), so Colab can clone it without
  a token. Never put tokens or keys in notebooks.
- On Colab, build the filtered train/val images on the fast local disk `/content/`
  from the raw zips (`prepare_local_cache`). Filtered images are NOT stored on Drive.
- Checkpoints (`last.pt`, `best.pt`) are written to Colab's local disk while training;
  `best.pt` is copied to Drive once when a run finishes. Drive keeps replaced/deleted
  files in its trash, so rewriting big files on Drive fills the 15 GB (Dec 2026).
  After a Colab disconnect, finished runs are skipped and the unfinished run restarts.
- Model weights do NOT stay on Drive: after each Colab session run
  `python -m brain_mri_preprocessing.offload` on the laptop. It moves every finished
  `best.pt` to `G:/brain_mri_data/models/` (hash-checked) and leaves a small note on
  Drive. Then the user empties the Drive trash.

## Google Drive folder structure
```
MyDrive/brain-mri/
├── dataset/
│   ├── raw/                 original Figshare files, never edited
│   ├── splits/
│   │   ├── split.csv        patient-level train/val/test for every image
│   │   └── folds.csv        5 patient-level folds (robustness check)
│   (no cache/ on Drive: filtered images are rebuilt on Colab / kept on the laptop
│    in G:/brain_mri_data/cache, to save Drive space)
├── models/
│   └── <model>/<setup>/seed_<n>/        e.g. resnet50/sobel/seed_0/
│       ├── config.yaml      exact settings + git commit hash
│       ├── best.pt          best weights, written once; moved to the laptop by offload.py
│       ├── history.csv      loss/accuracy per epoch
│       └── val_metrics.json
├── results/
│   ├── runs.csv             one row per run: model, setup, seed, metrics, time
│   ├── tuning_runs.csv      Phase 5b tuning runs (their weights live on the laptop)
│   ├── tables/              summary tables (CSV and LaTeX)
│   └── test/                final test results only (Phase 9)
└── figures/                 all figures (PNG + PDF)
```
- Train/val/test are NOT separate image copies. Images are stored once, and
  `split.csv` says which split each image and patient belongs to.
- Setup names are short, safe folder names: single filters (`sobel`,
  `gamma_0.7`), chains (`chain_a__b`), stacks (`stack_a__b__c`).
  Stacks have no cache of their own; they load the single-filter caches.
- Never empty the Drive trash or delete user files outside `brain-mri/`; the user does that.
- Drive space is limited (15 GB free). Keep only `best.pt` after a run, and
  warn me if the project folder grows past about 10 GB.

## GitHub repository structure
```
<repo>/
├── .github/workflows/ci.yml    ruff + pytest on every push
├── app/                        Gradio demo website
├── configs/                    paths.yaml, experiment YAML files
├── docs/                       data_audit.md, figures/ for the README
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_filters_visualisation.ipynb
│   ├── 03_train_colab.ipynb
│   └── 04_results_analysis.ipynb
├── paper/                      outline and drafts
├── src/<package>/              data, filters, models, train, evaluate, gradcam, predictor
├── tests/
├── CLAUDE.md  PLAN.md  PROGRESS.md
├── README.md  LICENSE  CITATION.cff
├── pyproject.toml              package metadata, ruff config
├── requirements.txt            training (pinned)
├── requirements-app.txt        website, CPU-only PyTorch
└── .pre-commit-config.yaml     ruff, nbstripout, trailing whitespace
```

## Non-negotiable rules
- Patient-level split only. No patient appears in more than one of train/val/test.
- The test set is used ONCE, in Phase 9. All choices are made on validation.
- Never commit the dataset, cache, checkpoints or secrets. Use `.gitignore`.
- Model weights are published on the Hugging Face Hub, not in Git.
- Every run is reproducible: fixed seeds, saved config, git commit hash logged.
- The demo website always shows: "Research demo only. Not a medical device."

## Code and Git style
- Python 3.10+, type hints, short functions with docstrings.
- Settings in YAML files in `configs/`, never hard-coded paths.
- ruff for formatting and linting; pytest for tests; both run in CI.
- Small commits with clear messages in Conventional Commits style
  (`feat: add CLAHE filter`, `fix: scale log transform`, `docs: update README`).
- One GitHub Issue per phase, closed by the commit that finishes it.
- Tag releases: `v0.1` when the demo website works, `v1.0` when the study is done.
