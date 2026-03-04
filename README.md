RoadSense: Authenticity-Aware Real-Time Driver Alerts
===============================================

Purpose
-------
End-to-end ADAS-style pipeline for German traffic sign detection/classification, pothole detection, counterfeit sign detection, and violation alerting with the novel Counterfeit-Aware Temporal Violation Gating (C-TVG).

Repo Layout
-----------
- [configs](configs): YAML configs for training, inference, evaluation.
- [src](src): Data, models, training, inference, violation engine, utilities.
- [notebooks](notebooks): Colab-friendly workflows (data prep, training, eval).
- [docs](docs): Plans, experiment logs, benchmark report.
- [outputs](outputs): Checkpoints, metrics, logs, qualitative results (git-ignored by default if added).

Quickstart (Local CPU/GPU)
--------------------------
Run from the **project root** (RoadSense/).

1) Create environment:
   - `python -m venv .venv && source .venv/bin/activate`  (or `\.venv\Scripts\activate` on Windows)
   - `pip install -r requirements.txt`
2) Download sample data (optional; for GTSDB use Kaggle or place data under `data/raw/`):
   - `python src/data/download_samples.py --dest data/raw`
3) Prepare splits (uses `data/raw/images` + `data/raw/labels` .npz, or set `use_gtsdb: true` for GTSDB):
   - `python src/data/prepare_splits.py --config configs/data_debug.yaml`
4) Train multitask detector (resumes from `outputs/checkpoints/last.ckpt` if present):
   - `python src/training/train_multitask.py --config configs/train_debug.yaml`
   - For environments that restrict multiprocessing, set `data.num_workers: 0` in the train config.
5) Run real-time demo (webcam or video file):
   - `python src/inference/realtime.py --config configs/inference.yaml --source 0`
   - Stop compliance: see `stop_violation` block in configs/inference.yaml (motion-aware; requires scene motion for stop alerts).
6) Evaluate (detection + authenticity metrics):
   - `python src/eval/run_evaluation.py --config configs/eval.yaml`

Colab Notes
-----------
- Use the notebooks under [notebooks](notebooks) in order (01 → 03). Each notebook is short-run friendly (<90 minutes) and auto-saves checkpoints/metrics to `/content/drive/MyDrive/RoadSense/outputs` by default.
- Checkpoint resume is automatic: the latest `last.ckpt` is loaded if found.

Label schema and data
---------------------
- **Unified schema**: `src/data/label_schema.py` defines deterministic class IDs (43 GTSDB sign classes + 1 pothole), violation-sign set, and box/label/fake-flag validation.
- **Fake-sign synthesis**: Stronger perturbations (print noise, warp, sticker overlay) in `src/data/datasets.py`; config-driven in `configs/data_debug.yaml`.

Novelty: Counterfeit-Aware Temporal Violation Gating (C-TVG)
-----------------------------------------------------------
- Alerts fire only when sign detection, authenticity confidence, and temporal driving context agree.
- Reduces false alerts from spoofed signs via authenticity gating + temporal smoothing and cooldown.
- **Violation taxonomy**: Explicit reasons (authentic_violation, suppressed_fake, suppressed_cooldown, suppressed_not_moving, etc.) and event logging (JSON/CSV) for interpretability.

Project contribution (research-grade)
-------------------------------------
- **Explainable Violation Timeline** (`src/violation/explainable_timeline.py`): Per-alert explanation trail — why an alert fired or was suppressed (fake, cooldown, low conf, non-violation sign). Supports audit and academic reporting.

Testing
-------
From project root (conftest adds `src` to path):
- `pytest tests/ -v`  — smoke, label schema, violation engine, data integrity (13 tests).
- Optional: `ruff check src tests`, `mypy src`.

Reproducibility
---------------
- All configs are YAML and captured alongside checkpoints.
- Metrics logged to CSV in `outputs/metrics`. Checkpoints store model, optimizer, scheduler, and epoch/global step for resume.

License
-------
Open-source datasets and libraries only; see dataset licenses in their respective repos. This codebase is MIT licensed (to be set by user).
