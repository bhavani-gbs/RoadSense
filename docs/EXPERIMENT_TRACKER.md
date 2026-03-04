# Experiment Tracker

## How to log
- Record config path, dataset split version, and hardware.
- Include runtime, resume status, and notes.
- Append metrics per run (mAP, AUROC, ECE, event F1, FPS, alert delay).

## Template
| Date | Run        | Config            | Dataset   | Notes              | mAP | AUROC (auth) | ECE | Event F1 | FPS |
|------|------------|-------------------|-----------|--------------------|-----|--------------|-----|----------|-----|
| ...  | debug_multitask | train_debug.yaml | debug npz | num_workers=0, 2 ep | —   | 0.5         | 0.05 | —       | —   |

## Entries
- **Debug run**: train_debug.yaml, 2 epochs, num_classes=44, resume with head re-init. Val avg_detections 5→7; authenticity F1 1.0, ECE ~0.05 on small val. Smoke/label_schema/violation_engine/data_integrity tests pass.
- **Full GTSDB run (2026-03-03)**: train_full.yaml, 20 epochs, batch_size=8, num_classes=44, use_gtsdb=true, splits train/val/test=1083/232/233. Best checkpoint evaluated: AUROC 0.544, F1 0.770, ECE 0.333 (detection mAP not computed yet); stop_violation thresholds tuned on recorded clips.
