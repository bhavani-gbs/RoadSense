"""Tests for behavior-level stop-sign compliance tracking."""

from violation.stop_event import StopEventReason, StopObservation, StopSignComplianceTracker


def test_violation_when_stop_sign_disappears_while_moving():
    tracker = StopSignComplianceTracker(
        conf_thresh=0.5,
        auth_thresh=0.5,
        confirm_frames=2,
        min_stop_frames=3,
        miss_tolerance=1,
        min_bbox_area=0.0,
        cooldown_frames=2,
    )

    obs = {7: StopObservation(det_conf=0.9, auth_score=0.9, bbox_area=3000)}
    tracker.step_frame(obs, moving=True)   # visible 1
    tracker.step_frame(obs, moving=True)   # visible 2 -> event active
    tracker.step_frame({}, moving=True)    # missing 1
    events = tracker.step_frame({}, moving=True)  # missing 2 -> violation

    assert len(events) == 1
    assert events[0].violation is True
    assert events[0].reason == StopEventReason.VIOLATION_NO_STOP.value


def test_compliant_stop_when_vehicle_pauses_long_enough():
    tracker = StopSignComplianceTracker(
        conf_thresh=0.5,
        auth_thresh=0.5,
        confirm_frames=2,
        min_stop_frames=2,
        miss_tolerance=2,
        min_bbox_area=0.0,
        cooldown_frames=2,
    )

    obs = {3: StopObservation(det_conf=0.92, auth_score=0.91, bbox_area=2800)}
    tracker.step_frame(obs, moving=True)
    tracker.step_frame(obs, moving=True)
    tracker.step_frame(obs, moving=False)  # stopped 1
    events = tracker.step_frame(obs, moving=False)  # stopped 2 -> compliant

    assert len(events) == 1
    assert events[0].violation is False
    assert events[0].reason == StopEventReason.COMPLIANT_STOP.value


def test_low_authenticity_does_not_start_stop_event():
    tracker = StopSignComplianceTracker(
        conf_thresh=0.5,
        auth_thresh=0.8,
        confirm_frames=2,
        min_stop_frames=2,
        miss_tolerance=1,
        min_bbox_area=0.0,
        cooldown_frames=1,
    )

    fake_obs = {1: StopObservation(det_conf=0.95, auth_score=0.2, bbox_area=2500)}
    tracker.step_frame(fake_obs, moving=True)
    tracker.step_frame(fake_obs, moving=True)
    events = tracker.step_frame({}, moving=True)

    assert events == []
