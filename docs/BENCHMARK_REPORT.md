# Benchmark Report

## Setup
- **Hardware**: CPU (debug runs); for production use GPU (e.g. Colab T4).
- **Datasets**: Debug subset (data/raw/images + labels .npz); full GTSDB via `use_gtsdb: true` in data config.
- **Configs**: `configs/train_debug.yaml`, `configs/train_full.yaml`, `configs/eval.yaml`.

## Results

### Debug subset

| Metric   | Value (debug run) | Notes |
|----------|-------------------|--------|
| mAP      | —                 | Not computed in current eval script; val uses avg_detections. |
| AUROC    | 0.42–0.50         | Authenticity; can be 0.5/nan when only one class in val. |
| F1 (auth)| 0.86–1.0          | Authenticity binary F1. |
| ECE      | 0.05–0.24         | Expected calibration error (authenticity). |
| Val avg detections | 5–7  | Per image (debug batch). |

### Full GTSDB run (train_full.yaml, splits 1083/232/233)

| Metric   | Value | Notes |
|----------|-------|-------|
| mAP      | —     | Not computed yet in eval script. |
| AUROC    | 0.544 | Authenticity (best.ckpt). |
| F1 (auth)| 0.770 | Authenticity binary F1. |
| ECE      | 0.333 | Calibration (authenticity). |

## Planned / extended
- Detection: mAP50-95, per-class precision/recall.
- Violation events: event-level precision/recall/F1, alert delay (when event logs are evaluated); stop compliance tracker ready for logging.
- Robustness: night/rain/blur/occlusion/fake perturbation toggles in eval.
- Latency: FPS and stage-wise timing on target hardware.

## Error analysis
- Track false alerts under spoofed signs; use violation event log and explainable timeline.
- Inspect top false positives/negatives with visualization (qualitative outputs).
