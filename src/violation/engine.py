"""
Counterfeit-Aware Temporal Violation Gating (C-TVG) with explicit violation taxonomy,
temporal state transitions, cooldown/debounce, and event-level logging.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from data.label_schema import get_class_name, is_violation_sign


class ViolationReason(str, Enum):
    """Explicit violation taxonomy for explainability."""
    AUTHENTIC_VIOLATION = "authentic_violation"      # Real sign, violation context
    SUPPRESSED_FAKE = "suppressed_fake"               # Low authenticity, no alert
    SUPPRESSED_LOW_CONF = "suppressed_low_conf"       # Low detection confidence
    SUPPRESSED_COOLDOWN = "suppressed_cooldown"       # In cooldown
    SUPPRESSED_SHORT_DURATION = "suppressed_short"    # Not enough consecutive frames
    SUPPRESSED_NO_MOTION = "suppressed_not_moving"    # Stop sign but vehicle not moving
    NON_VIOLATION_SIGN = "non_violation_sign"         # Sign type not in violation set


@dataclass
class ViolationEvent:
    """Single logged event for JSON/CSV export."""
    frame_idx: int
    track_id: int
    reason: str
    class_id: int
    class_name: str
    det_conf: float
    auth_score: float
    alert_fired: bool
    moving: bool


@dataclass
class ViolationState:
    track_id: int
    cooldown: int = 0
    active_frames: int = 0
    last_alert_frame: int = -1
    authenticity_buffer: List[float] = field(default_factory=list)
    confidence_buffer: List[float] = field(default_factory=list)
    last_class_id: int = -1


class CounterfeitAwareTemporalGate:
    """C-TVG with violation taxonomy, authenticity-aware suppression, and event logging."""

    def __init__(
        self,
        cooldown_frames: int = 15,
        min_duration: int = 3,
        violation_window: int = 12,
        auth_thresh: float = 0.5,
        conf_thresh: float = 0.3,
    ):
        self.cooldown_frames = cooldown_frames
        self.min_duration = min_duration
        self.violation_window = violation_window
        self.auth_thresh = auth_thresh
        self.conf_thresh = conf_thresh
        self.states: Dict[int, ViolationState] = {}
        self.frame_idx = 0
        self.event_log: List[ViolationEvent] = []

    def step(
        self,
        track_id: int,
        det_conf: float,
        auth_score: float,
        class_id: int = -1,
        moving: bool = True,
    ) -> Tuple[bool, ViolationReason]:
        """
        Returns (should_alert, reason). Authenticity-aware: suppress when likely fake.
        """
        state = self.states.setdefault(track_id, ViolationState(track_id=track_id))
        state.last_class_id = class_id if class_id >= 0 else state.last_class_id
        state.cooldown = max(0, state.cooldown - 1)
        state.authenticity_buffer.append(auth_score)
        state.confidence_buffer.append(det_conf)
        if len(state.authenticity_buffer) > self.violation_window:
            state.authenticity_buffer.pop(0)
        if len(state.confidence_buffer) > self.violation_window:
            state.confidence_buffer.pop(0)

        avg_auth = sum(state.authenticity_buffer) / len(state.authenticity_buffer)
        avg_conf = sum(state.confidence_buffer) / len(state.confidence_buffer)

        # Taxonomy: decide reason and whether to count as "active" toward alert
        if state.cooldown > 0:
            reason = ViolationReason.SUPPRESSED_COOLDOWN
        elif avg_auth < self.auth_thresh:
            reason = ViolationReason.SUPPRESSED_FAKE
        elif avg_conf < self.conf_thresh:
            reason = ViolationReason.SUPPRESSED_LOW_CONF
        elif not is_violation_sign(state.last_class_id):
            reason = ViolationReason.NON_VIOLATION_SIGN
        else:
            is_stop = state.last_class_id == 14
            if is_stop and not moving:
                reason = ViolationReason.SUPPRESSED_NO_MOTION
            else:
                reason = ViolationReason.AUTHENTIC_VIOLATION
                state.active_frames += 1

        if reason != ViolationReason.AUTHENTIC_VIOLATION:
            state.active_frames = 0

        should_alert = (
            state.active_frames >= self.min_duration
            and state.cooldown == 0
            and reason == ViolationReason.AUTHENTIC_VIOLATION
        )
        if should_alert:
            state.cooldown = self.cooldown_frames
            state.last_alert_frame = self.frame_idx
            state.active_frames = 0
        elif state.active_frames < self.min_duration and reason == ViolationReason.AUTHENTIC_VIOLATION:
            reason = ViolationReason.SUPPRESSED_SHORT_DURATION

        self.event_log.append(
            ViolationEvent(
                frame_idx=self.frame_idx,
                track_id=track_id,
                reason=reason.value,
                class_id=state.last_class_id,
                class_name=get_class_name(state.last_class_id),
                det_conf=avg_conf,
                auth_score=avg_auth,
                alert_fired=should_alert,
                moving=moving,
            )
        )
        self.frame_idx += 1
        return should_alert, reason

    def get_events(self) -> List[ViolationEvent]:
        return list(self.event_log)

    def write_events_csv(self, path: str) -> None:
        import csv
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame_idx", "track_id", "reason", "class_id", "class_name", "det_conf", "auth_score", "alert_fired", "moving"])
            for e in self.event_log:
                w.writerow([e.frame_idx, e.track_id, e.reason, e.class_id, e.class_name, e.det_conf, e.auth_score, e.alert_fired, e.moving])

    def write_events_json(self, path: str) -> None:
        import json
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = [
            {
                "frame_idx": e.frame_idx,
                "track_id": e.track_id,
                "reason": e.reason,
                "class_id": e.class_id,
                "class_name": e.class_name,
                "det_conf": e.det_conf,
                "auth_score": e.auth_score,
                "alert_fired": e.alert_fired,
                "moving": e.moving,
            }
            for e in self.event_log
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=0)
