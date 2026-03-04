"""Stop-sign compliance tracking for behavior-level violation detection."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from enum import Enum
import os
from typing import Dict, List


class StopEventReason(str, Enum):
    COMPLIANT_STOP = "compliant_stop"
    VIOLATION_NO_STOP = "violation_no_stop"


@dataclass
class StopObservation:
    det_conf: float
    auth_score: float
    bbox_area: float


@dataclass
class StopComplianceEvent:
    frame_idx: int
    track_id: int
    reason: str
    violation: bool
    det_conf: float
    auth_score: float
    bbox_area: float
    moving: bool
    stopped_frames: int


@dataclass
class _StopTrackState:
    visible_frames: int = 0
    missing_frames: int = 0
    stopped_frames: int = 0
    cooldown: int = 0
    event_active: bool = False
    last_conf: float = 0.0
    last_auth: float = 0.0
    last_area: float = 0.0


class StopSignComplianceTracker:
    """
    Track stop-sign encounters and emit a violation when the vehicle appears
    to pass the sign without pausing for enough frames.
    """

    def __init__(
        self,
        conf_thresh: float = 0.7,
        auth_thresh: float = 0.6,
        confirm_frames: int = 3,
        min_stop_frames: int = 4,
        miss_tolerance: int = 4,
        min_bbox_area: float = 1200.0,
        cooldown_frames: int = 30,
    ) -> None:
        self.conf_thresh = conf_thresh
        self.auth_thresh = auth_thresh
        self.confirm_frames = confirm_frames
        self.min_stop_frames = min_stop_frames
        self.miss_tolerance = miss_tolerance
        self.min_bbox_area = min_bbox_area
        self.cooldown_frames = cooldown_frames

        self.frame_idx = 0
        self._states: Dict[int, _StopTrackState] = {}
        self._events: List[StopComplianceEvent] = []

    def step_frame(self, observations: Dict[int, StopObservation], moving: bool) -> List[StopComplianceEvent]:
        """Advance one frame with current stop-sign observations keyed by track_id."""
        self.frame_idx += 1
        events: List[StopComplianceEvent] = []

        for state in self._states.values():
            state.cooldown = max(0, state.cooldown - 1)

        seen = set(observations.keys())
        for track_id, obs in observations.items():
            state = self._states.setdefault(track_id, _StopTrackState())
            state.last_conf = obs.det_conf
            state.last_auth = obs.auth_score
            state.last_area = obs.bbox_area

            valid = (
                obs.det_conf >= self.conf_thresh
                and obs.auth_score >= self.auth_thresh
                and obs.bbox_area >= self.min_bbox_area
            )

            if not valid:
                self._handle_missing(track_id, state, moving, events)
                continue

            state.missing_frames = 0
            if state.cooldown > 0:
                state.visible_frames = 0
                state.event_active = False
                state.stopped_frames = 0
                continue

            state.visible_frames += 1
            if not state.event_active and state.visible_frames >= self.confirm_frames:
                state.event_active = True
                state.stopped_frames = 0

            if state.event_active:
                if moving:
                    state.stopped_frames = 0
                else:
                    state.stopped_frames += 1
                if state.stopped_frames >= self.min_stop_frames:
                    event = self._emit_event(
                        track_id=track_id,
                        state=state,
                        reason=StopEventReason.COMPLIANT_STOP,
                        violation=False,
                        moving=moving,
                    )
                    events.append(event)
                    self._reset_after_event(state)

        for track_id, state in list(self._states.items()):
            if track_id in seen:
                continue
            self._handle_missing(track_id, state, moving, events)

            # Cleanup idle states to avoid unbounded growth.
            if (
                not state.event_active
                and state.cooldown == 0
                and state.visible_frames == 0
                and state.missing_frames > (self.miss_tolerance + 3)
            ):
                self._states.pop(track_id, None)

        self._events.extend(events)
        return events

    def get_events(self) -> List[StopComplianceEvent]:
        return list(self._events)

    def write_events_csv(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "frame_idx",
                    "track_id",
                    "reason",
                    "violation",
                    "det_conf",
                    "auth_score",
                    "bbox_area",
                    "moving",
                    "stopped_frames",
                ]
            )
            for event in self._events:
                writer.writerow(
                    [
                        event.frame_idx,
                        event.track_id,
                        event.reason,
                        event.violation,
                        event.det_conf,
                        event.auth_score,
                        event.bbox_area,
                        event.moving,
                        event.stopped_frames,
                    ]
                )

    def _handle_missing(
        self,
        track_id: int,
        state: _StopTrackState,
        moving: bool,
        events: List[StopComplianceEvent],
    ) -> None:
        if state.event_active:
            state.missing_frames += 1
            if not moving:
                state.stopped_frames += 1
                if state.stopped_frames >= self.min_stop_frames:
                    event = self._emit_event(
                        track_id=track_id,
                        state=state,
                        reason=StopEventReason.COMPLIANT_STOP,
                        violation=False,
                        moving=moving,
                    )
                    events.append(event)
                    self._reset_after_event(state)
                    return
            else:
                state.stopped_frames = 0

            if state.missing_frames > self.miss_tolerance:
                event = self._emit_event(
                    track_id=track_id,
                    state=state,
                    reason=StopEventReason.VIOLATION_NO_STOP,
                    violation=True,
                    moving=moving,
                )
                events.append(event)
                self._reset_after_event(state)
        else:
            state.visible_frames = max(0, state.visible_frames - 1)
            state.missing_frames += 1

    def _emit_event(
        self,
        track_id: int,
        state: _StopTrackState,
        reason: StopEventReason,
        violation: bool,
        moving: bool,
    ) -> StopComplianceEvent:
        return StopComplianceEvent(
            frame_idx=self.frame_idx,
            track_id=track_id,
            reason=reason.value,
            violation=violation,
            det_conf=state.last_conf,
            auth_score=state.last_auth,
            bbox_area=state.last_area,
            moving=moving,
            stopped_frames=state.stopped_frames,
        )

    def _reset_after_event(self, state: _StopTrackState) -> None:
        state.visible_frames = 0
        state.missing_frames = 0
        state.stopped_frames = 0
        state.event_active = False
        state.cooldown = self.cooldown_frames
