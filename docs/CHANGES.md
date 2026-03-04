# RoadSense Change Summary (updated)

## 1) Files changed / added

### New files
- `src/data/label_schema.py` — Unified label schema (GTSDB + pothole), violation taxonomy, box/label/fake validation.
- `src/violation/explainable_timeline.py` — Explainable violation timeline (per-alert explanation trail).
- `violation/stop_event.py` — Stop-sign compliance tracker (behavior-level) with reasons and event export.
- `tests/conftest.py` — Pytest path setup so `pytest tests/` works from project root.
- `tests/test_label_schema.py` — Label schema and validation tests.
- `tests/test_violation_engine.py` — C-TVG and explainable timeline tests.
- `tests/test_stop_event_tracker.py` — Stop compliance tracker tests.
- `tests/test_data_integrity.py` — Split files and sample structure checks.
- `docs/CHANGES.md` — This file.

### Modified files
- `src/data/prepare_splits.py` — GTSDB gt.txt support, label validation, deterministic fake variants, split seed.
- `src/data/datasets.py` — Stronger fake-sign synthesis (noise, warp, overlays); `synthesize_fake_sign(..., rng)`.
- `src/training/train_multitask.py` — Checkpoint load with shape mismatch (filter state_dict), num_workers=0–friendly.
- `src/eval/run_evaluation.py` — num_classes/auth_dim from config; metrics handle single-class AUROC.
- `src/eval/metrics.py` — AUROC nan/single-class handling.
- `src/inference/realtime.py` — Motion-aware stop compliance, scaled boxes, overlay with class/auth/track/alert; filtered state load.
- `src/violation/engine.py` — Adds `suppressed_not_moving`, motion flag, conf_thresh, CSV/JSON logging.
- `configs/data_debug.yaml` — (optional use_gtsdb; existing splits from images+labels.)
- `configs/train_debug.yaml` / `configs/train_full.yaml` — num_classes=44, num_workers=0 note; full run uses GTSDB.
- `configs/eval.yaml` — num_workers=0, num_classes, auth_dim.
- `configs/inference.yaml` — Stricter thresholds, stop_violation tuning, motion_thresh, best.ckpt default.
- `README.md` — Quickstart, testing, label schema, project contribution, stop compliance note.
- `docs/BENCHMARK_REPORT.md` — Debug + full run notes.
- `docs/EXPERIMENT_TRACKER.md` — Template and entries (debug + full GTSDB).

## 2) Metrics

- **Debug subset**: AUROC 0.5–0.86, F1 up to 1.0, ECE ~0.05 on small val. Training loss decreases (loss_total 2.2 → 1.35 over 2 epochs). Val avg_detections 5 → 7.
- **Full GTSDB run** (train_full.yaml, 20 epochs, splits 1083/232/233): AUROC 0.544, F1 0.770, ECE 0.333 (detection mAP not computed yet).

## 3) Tests run and results

- `python -m pytest tests/test_stop_event_tracker.py tests/test_violation_engine.py`: **6 passed** (stop compliance + C-TVG).
- Full suite `pytest tests/ -v` passes on latest debug run (smoke, label_schema, violation_engine, data_integrity).

## 4) Known limitations

- Debug data is small (images+labels npz); for higher scores use full GTSDB (`use_gtsdb: true`) or more data.
- Eval does not yet compute detection mAP (only authenticity and avg_detections).
- Real-time demo requires webcam/video; event log (write_events_csv/JSON) is available from the gate but not wired in inference CLI.
- num_workers=0 used in configs for environments that restrict multiprocessing; set to 2+ for faster runs where allowed.

## 5) Next research extensions

- Add mAP/compute_detection_metrics in eval; robustness perturbations (blur, night, etc.).
- Wire violation event logging and explainable timeline into inference CLI and eval.
- Pothole severity / risk prioritization module; optional counterfeit forensics (edge/frequency) fusion.
- ONNX export and FPS profiling on target hardware.
