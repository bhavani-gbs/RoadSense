import argparse
import os
import sys
from typing import Dict, List, Tuple

import cv2
import torch
from torchvision.ops import nms

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

from data.label_schema import get_class_name  # noqa: E402
from models.multitask_detector import MultitaskDetector  # noqa: E402
from utils.config import Config  # noqa: E402
from utils.tracking import IOUTracker, Track  # noqa: E402
from violation.engine import CounterfeitAwareTemporalGate  # noqa: E402
from violation.stop_event import StopObservation, StopSignComplianceTracker  # noqa: E402


def load_model(weights: str, num_classes: int, auth_dim: int, device: torch.device) -> MultitaskDetector:
    model = MultitaskDetector(num_classes=num_classes, auth_dim=auth_dim, pretrained=False)
    if os.path.exists(weights):
        ckpt = torch.load(weights, map_location=device)
        state = ckpt.get("model", ckpt)
        model_sd = model.state_dict()
        filtered = {k: v for k, v in state.items() if k in model_sd and model_sd[k].shape == v.shape}
        model.load_state_dict(filtered, strict=False)
        print(f"Loaded weights from {weights} ({len(filtered)}/{len(state)} keys)")
    else:
        print(f"Warning: weights not found at {weights}, using randomly initialized model")
    model.to(device)
    model.eval()
    return model


def preprocess(frame, image_size: int, device: torch.device) -> torch.Tensor:
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size, image_size))
    tensor = torch.from_numpy(img).float() / 255.0
    tensor = tensor.permute(2, 0, 1)
    return tensor.to(device)


def postprocess(
    detections: List[dict],
    conf_thresh: float,
    nms_thresh: float,
    scale_to: Tuple[int, int] | None = None,
) -> List[dict]:
    """Postprocess detections and optionally scale boxes to (width, height)."""
    outputs = []
    for det in detections:
        if len(det["boxes"]) == 0:
            outputs.append(det)
            continue
        scores = det["scores"]
        keep = scores >= conf_thresh
        boxes = det["boxes"][keep]
        scores = scores[keep]
        labels = det["labels"][keep]
        auth = det.get("authenticity", torch.zeros_like(scores))
        auth = auth[keep] if len(auth) else torch.zeros_like(scores)
        keep_idx = nms(boxes, scores, nms_thresh)
        boxes = boxes[keep_idx].cpu()
        if scale_to:
            w_orig, h_orig = scale_to
            scale_x, scale_y = w_orig / 640.0, h_orig / 640.0
            boxes = boxes.clone()
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
        det_out = {
            "boxes": boxes,
            "scores": scores[keep_idx].cpu(),
            "labels": labels[keep_idx].cpu(),
            "authenticity": auth[keep_idx].cpu(),
        }
        outputs.append(det_out)
    return outputs


def associate_det_to_track(
    box: torch.Tensor,
    tracks: List[Track],
    tracker: IOUTracker,
) -> Track | None:
    """Return the track with highest IoU to this box, or None."""
    if not tracks:
        return None
    box_t = tuple(box.tolist())
    best = max(tracks, key=lambda t: tracker.iou(t.bbox, box_t))
    if tracker.iou(best.bbox, box_t) >= 0.1:
        return best
    return None


def draw(
    frame: "cv2.Mat",
    dets: List[dict],
    tracks: List[Track],
    tracker: IOUTracker,
    gate: CounterfeitAwareTemporalGate,
    alert_per_track: Dict[int, bool],
) -> "cv2.Mat":
    """Draw boxes with class name, confidence, authenticity, track id, and alert state."""
    h, w = frame.shape[:2]
    for det in dets:
        boxes = det["boxes"]
        scores = det["scores"]
        labels = det["labels"]
        auth = det.get("authenticity", torch.zeros(len(boxes)))
        for idx in range(len(boxes)):
            x1, y1, x2, y2 = map(int, boxes[idx])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            score = float(scores[idx])
            auth_score = float(auth[idx])
            label_id = int(labels[idx])
            name = get_class_name(label_id)
            is_authentic = auth_score >= gate.auth_thresh
            color = (0, 255, 0) if is_authentic else (0, 165, 255)  # green / orange
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            track = associate_det_to_track(det["boxes"][idx], tracks, tracker)
            track_id_str = f"T{track.track_id}" if track else "T?"
            alert_str = "ALERT" if (track and alert_per_track.get(track.track_id)) else ("FAKE?" if not is_authentic else "OK")
            line1 = f"{name} {score:.2f}"
            line2 = f"auth:{auth_score:.2f} {track_id_str} {alert_str}"
            cv2.putText(frame, line1, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            cv2.putText(frame, line2, (x1, max(32, y1 + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    for track in tracks:
        x1, y1, x2, y2 = map(int, track.bbox)
        cv2.putText(frame, f"ID {track.track_id}", (x1, min(h - 5, y2 + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Real-time demo with C-TVG")
    parser.add_argument("--config", type=str, default="configs/inference.yaml")
    parser.add_argument("--source", type=str, default=None, help="Video path or webcam index")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config).to_dict()
    source = args.source if args.source is not None else cfg.get("source", 0)
    weights = cfg.get("weights", "outputs/checkpoints/last.ckpt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(weights, num_classes=cfg.get("num_classes", 44), auth_dim=cfg.get("auth_dim", 128), device=device)
    tracker = IOUTracker(max_age=cfg.get("tracker", {}).get("max_age", 15), iou_thresh=cfg.get("tracker", {}).get("iou_thresh", 0.3))
    gate = CounterfeitAwareTemporalGate(
        cooldown_frames=cfg.get("alerts", {}).get("cooldown_frames", 15),
        min_duration=cfg.get("alerts", {}).get("min_duration_frames", 3),
        violation_window=cfg.get("alerts", {}).get("violation_window", 12),
        auth_thresh=cfg.get("auth_thresh", 0.5),
        conf_thresh=cfg.get("conf_thresh", 0.25),
    )
    stop_cfg = cfg.get("stop_violation", {})
    stop_sign_class_id = int(stop_cfg.get("stop_sign_class_id", 14))
    stop_tracker = StopSignComplianceTracker(
        conf_thresh=float(stop_cfg.get("conf_thresh", cfg.get("conf_thresh", 0.4))),
        auth_thresh=float(stop_cfg.get("auth_thresh", cfg.get("auth_thresh", 0.6))),
        confirm_frames=int(stop_cfg.get("confirm_frames", 3)),
        min_stop_frames=int(stop_cfg.get("min_stop_frames", 4)),
        miss_tolerance=int(stop_cfg.get("miss_tolerance_frames", 4)),
        min_bbox_area=float(stop_cfg.get("min_bbox_area", 1200.0)),
        cooldown_frames=int(stop_cfg.get("cooldown_frames", 30)),
    )

    cap = cv2.VideoCapture(0 if source == "0" or source == 0 else source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source {source}")

    out_writer = None
    if cfg.get("logging", {}).get("save_video", False):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(cfg.get("logging", {}).get("output_path", "outputs/qualitative/demo.mp4"), fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

    try:
        frame_h, frame_w = int(cap.get(4)), int(cap.get(3))
        alert_per_track: Dict[int, bool] = {}
        prev_gray = None
        motion_thresh = cfg.get("motion_thresh", 5.0)
        stop_violation_banner = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            moving = False
            if prev_gray is not None:
                motion_score = float(cv2.absdiff(gray, prev_gray).mean())
                moving = motion_score >= motion_thresh
            prev_gray = gray
            img_tensor = preprocess(frame, cfg.get("image_size", 640), device)
            with torch.no_grad():
                detections, _ = model([img_tensor])
            detections = postprocess(
                detections,
                conf_thresh=cfg.get("conf_thresh", 0.25),
                nms_thresh=cfg.get("nms_thresh", 0.45),
                scale_to=(frame_w, frame_h),
            )

            track_inputs = []
            for det in detections:
                for i in range(len(det["boxes"])):
                    box = det["boxes"][i].tolist()
                    score = det["scores"][i].item()
                    label = int(det["labels"][i])
                    track_inputs.append((*box, score, label))
            tracks = tracker.update(track_inputs)

            alert_per_track = {}
            stop_observations: Dict[int, StopObservation] = {}
            for det in detections:
                auth_scores = det.get("authenticity", [])
                for i in range(len(det["boxes"])):
                    auth_score = float(auth_scores[i]) if len(auth_scores) > i else 0.0
                    track = associate_det_to_track(det["boxes"][i], tracks, tracker)
                    if track is None:
                        continue
                    class_id = int(det["labels"][i])
                    if class_id == stop_sign_class_id:
                        box = det["boxes"][i]
                        x1, y1, x2, y2 = map(float, box.tolist())
                        bbox_area = max(0.0, (x2 - x1)) * max(0.0, (y2 - y1))
                        obs = StopObservation(
                            det_conf=float(det["scores"][i]),
                            auth_score=auth_score,
                            bbox_area=bbox_area,
                        )
                        existing = stop_observations.get(track.track_id)
                        if existing is None or obs.det_conf > existing.det_conf:
                            stop_observations[track.track_id] = obs
                        continue
                    alert, _ = gate.step(track.track_id, float(det["scores"][i]), auth_score, class_id=class_id, moving=moving)
                    alert_per_track[track.track_id] = alert_per_track.get(track.track_id, False) or alert

            stop_events = stop_tracker.step_frame(stop_observations, moving=moving)
            for event in stop_events:
                if event.violation:
                    alert_per_track[event.track_id] = True
                    stop_violation_banner = 30

            if any(alert_per_track.values()):
                cv2.putText(frame, "ALERT", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            if stop_violation_banner > 0:
                cv2.putText(
                    frame,
                    "STOP VIOLATION: did not stop",
                    (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2,
                )
                stop_violation_banner -= 1

            frame = draw(frame, detections, tracks, tracker, gate, alert_per_track)
            cv2.imshow("ALP_Det", frame)
            if out_writer:
                out_writer.write(frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        stop_events_path = cfg.get("logging", {}).get("stop_events_path", "outputs/metrics/stop_events.csv")
        stop_tracker.write_events_csv(stop_events_path)
        cap.release()
        if out_writer:
            out_writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
