# Brain Tumour MRI Preprocessing Study

[![CI](https://github.com/fardinabdullah/brain-mri-preprocessing/actions/workflows/ci.yml/badge.svg)](https://github.com/fardinabdullah/brain-mri-preprocessing/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Which image preprocessing helps brain tumour MRI classification?**
A patient-level comparison of filters, filter chains and multi-channel filter
stacking across CNN and transformer models.

> Work in progress. See [PLAN.md](PLAN.md) for the plan and
> [PROGRESS.md](PROGRESS.md) for progress.

## Origin

This project extends an earlier group course project that I led, where I built
the full pipeline. Credit to my teammates: _names to be added_.

## Quick start (laptop)

```bash
uv venv --python 3.12 .venv
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt -r requirements-dev.txt
uv pip install -e . --no-deps
pre-commit install
pytest
```

## Run the demo website (laptop)

```bash
uv pip install -r requirements-app.txt --index-strategy unsafe-best-match
python app/app.py
```
Then open http://127.0.0.1:7860 in your browser. The model is a placeholder
for now (fixed fake results); the real model is plugged in at the end.

**Research demo only. Not a medical device.**
