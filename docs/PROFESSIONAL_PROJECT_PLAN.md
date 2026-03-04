# Professional Project Plan

## Project Title
Real-Time In-Car Traffic Sign, Pothole, and Violation Detection with Counterfeit Sign Awareness

## Scope
Build a research-grade ADAS-style pipeline that:
1. Detects and classifies German traffic signs in real time.
2. Detects potholes from front camera feed.
3. Detects fake/counterfeit/spoofed signs.
4. Triggers immediate driver alerts for likely violations.

## Hard Constraints
1. Budget: zero paid tools/datasets.
2. Training environment: free Google Colab GPU with session interruptions.
3. Runtime goal: edge-feasible and near real-time.

## Core Novelty (Academic Contribution)
Counterfeit-resilient violation reasoning:
1. Predict sign authenticity score for each detected sign.
2. Use authenticity confidence inside violation decision logic.
3. Confirm violation only when sign validity + scene context + temporal vehicle behavior agree.

Expected research claim:
- Reduced false violation alerts under fake/spoofed signs while keeping true violation recall high.

## System Architecture
1. Input: in-car front camera stream.
2. Perception (frame-level):
- Sign detection/classification.
- Pothole detection.
- Authenticity estimation for signs.
3. Tracking (short-term temporal):
- Track signs, lane markers, and vehicle trajectories across frames.
4. Violation reasoning (event-level):
- Rule engine + temporal state machine + authenticity gating.
5. HMI alerting:
- Immediate visual/audio warning with cooldown/debounce.
6. Logging:
- Save event metadata for offline evaluation and paper results.

## Work Packages

### WP1 - Data Engineering
1. Traffic signs: GTSDB/GTSRB for German sign detection/classification.
2. Potholes: free road-damage/pothole datasets.
3. Fake signs:
- Synthetic perturbations (print artifacts, overlays, geometric distortions, stickers).
- Hard negatives from non-sign objects.
4. Violation events:
- Annotate event start/end and severity in short driving clips.

Deliverables:
- Unified label schema and conversion scripts.
- Train/val/test splits with no leakage.

### WP2 - Multi-Task Perception Model
1. Start with lightweight detector (small backbone for Colab feasibility).
2. Heads:
- Sign class head.
- Pothole head.
- Authenticity head.
3. Training:
- Mixed-task mini-batches.
- Task-balanced loss weights.

Deliverables:
- Baseline mAP and latency profile.

### WP3 - Violation Engine (Real-Time)
1. Build temporal state machines per violation type.
2. Example events:
- Speed-limit non-compliance.
- No-entry breach.
- Signal/lane related violations (based on available labels).
3. Add authenticity gate:
- Lower confidence or suppress alert when sign is likely fake.

Deliverables:
- Event-level precision/recall/F1 and detection delay.

### WP4 - Deployment-Focused Inference
1. Export model to ONNX.
2. Optional acceleration path (ONNX Runtime / TensorRT where available).
3. End-to-end profiling:
- FPS, per-stage latency, memory usage.

Deliverables:
- Reproducible profiling table on target hardware.

### WP5 - Academic Validation
1. Baselines:
- No authenticity branch.
- No temporal logic.
2. Ablations:
- Authenticity gating thresholds.
- Task loss weights.
3. Robustness:
- Night, rain, motion blur, occlusion, counterfeit signs.
4. Statistical reporting:
- Mean/std over multiple seeds.

Deliverables:
- Publication-ready tables and error analysis.

## Evaluation Metrics
1. Detection/classification: mAP50-95, precision, recall.
2. Authenticity branch: AUROC, F1, calibration (ECE).
3. Violation detection: event precision/recall/F1, alert delay.
4. Real-time performance: FPS, end-to-end latency, false alerts per minute.

## Colab Execution Strategy (Must Follow)
1. Keep each run short (60-120 minutes).
2. Save checkpoints every epoch and periodic step intervals.
3. Persist:
- Model state
- Optimizer state
- Scheduler state
- Epoch/global step
- Best metrics
- Full config (YAML/JSON)
4. Resume policy:
- On startup, auto-find latest checkpoint and continue.
5. Save outputs to persistent storage after each run:
- Checkpoints
- Metrics CSV
- Training logs
- Validation predictions

## Suggested Repository Layout
```text
RoadSense/
  docs/
    PROFESSIONAL_PROJECT_PLAN.md
    EXPERIMENT_TRACKER.md
  data/
    raw/
    processed/
    splits/
  notebooks/
    01_data_prep.ipynb
    02_train_multitask.ipynb
    03_train_authenticity.ipynb
    04_violation_engine_eval.ipynb
  src/
    data/
    models/
    training/
    inference/
    violation/
    utils/
  outputs/
    checkpoints/
    metrics/
    logs/
    qualitative/
```

## Milestone Plan
1. M1 (Week 1): Data schema + conversion + baseline detector.
2. M2 (Week 2-3): Sign + pothole multi-task training.
3. M3 (Week 4): Fake-sign authenticity branch.
4. M4 (Week 5): Violation state machine + alerting.
5. M5 (Week 6): Ablations + robustness + profiling.
6. M6 (Week 7): Final report/paper assets.

## Immediate Next Actions
1. Finalize target violations list (exact events).
2. Freeze dataset list and annotation schema.
3. Implement checkpoint-safe training template.
4. Run first baseline and record latency + mAP.
