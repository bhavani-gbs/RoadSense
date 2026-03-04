"""Tests for C-TVG violation engine and explainable timeline."""
import pytest

from violation.engine import CounterfeitAwareTemporalGate, ViolationReason
from violation.explainable_timeline import explain_alert_trail, summary_stats


def test_gate_suppresses_fake():
    gate = CounterfeitAwareTemporalGate(cooldown_frames=2, min_duration=2, violation_window=5, auth_thresh=0.5)
    # Low auth -> suppressed
    alert, reason = gate.step(1, 0.9, 0.2, class_id=14)
    assert alert is False
    assert reason == ViolationReason.SUPPRESSED_FAKE


def test_gate_cooldown():
    gate = CounterfeitAwareTemporalGate(cooldown_frames=3, min_duration=1, violation_window=2, auth_thresh=0.5)
    # First step: high auth+conf and violation sign 14 -> alert can fire (min_duration=1)
    alert, _ = gate.step(1, 0.9, 0.8, class_id=14)
    assert alert is True
    # Next step must be suppressed (cooldown)
    alert2, reason2 = gate.step(1, 0.9, 0.8, class_id=14)
    assert alert2 is False
    assert reason2 == ViolationReason.SUPPRESSED_COOLDOWN


def test_explain_trail():
    gate = CounterfeitAwareTemporalGate(cooldown_frames=2, min_duration=1, violation_window=2, auth_thresh=0.5)
    gate.step(1, 0.9, 0.2, class_id=14)
    gate.step(1, 0.9, 0.8, class_id=14)
    events = gate.get_events()
    lines = explain_alert_trail(events, track_id=1)
    assert len(lines) >= 1
    stats = summary_stats(events)
    assert stats["total_events"] == 2
    assert "alerts_fired" in stats
