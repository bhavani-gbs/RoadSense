# Status Log

## Completed
- Repository scaffolding (configs/, src/, notebooks/, docs/, outputs/).
- **Unified label schema** (GTSDB 43 + pothole, violation taxonomy, box/label/fake validation).
- **Data pipeline**: prepare_splits with GTSDB gt.txt support and images+labels npz; stronger fake-sign synthesis.
- **Multitask detector** training with checkpoint resume (including shape mismatch when num_classes changes).
- **Real-time inference** with tracking, C-TVG, scaled boxes, overlay (class name, confidence, authenticity, track id, alert state).
- **Violation engine**: C-TVG with explicit violation taxonomy, event logging (JSON/CSV), authenticity-aware suppression, motion-aware stop compliance gate.
- **Explainable Violation Timeline**: per-alert explanation trail for interpretability.
- **Evaluation** harness with detection/authenticity metrics; single-class AUROC handling.
- **Tests**: key suites (stop event tracker, violation_engine, label_schema, data_integrity) — all passing.
- Documentation: README, BENCHMARK_REPORT, EXPERIMENT_TRACKER, CHANGES.

## In progress / risks
- Full dataset: use GTSDB (`use_gtsdb: true`) or more npz data for higher metrics.
- Authenticity branch benefits from more synthetic/hard-negative fake data.
- Latency (ONNX/TensorRT) not yet profiled.
- Event logging in inference CLI (gate.write_events_*) not yet wired; use from Python API.
- Stop compliance thresholds tuned on recorded clips; may need scenario-specific adjustment.

## Next steps
1. Compute detection mAP/precision-recall in eval script; add robustness toggles.
2. Wire violation/stop event export in realtime.py (e.g., on exit) and surface alert reasons.
3. Profile latency (ONNX/TensorRT) and FPS; tune stop thresholds per deployment.
4. Optional: pothole severity module; ONNX export and FPS profiling.
