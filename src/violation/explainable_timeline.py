"""
Explainable Violation Timeline: per-alert explanation trail for academic interpretability.
Produces human-readable reasons why an alert fired or was suppressed.
"""
from typing import List

from violation.engine import ViolationEvent, ViolationReason


def explain_alert_trail(events: List[ViolationEvent], track_id: int | None = None) -> List[str]:
    """
    Build a list of explanation strings for the given events (optionally filter by track_id).
    Each string describes why at that step the alert fired or was suppressed.
    """
    lines = []
    for e in events:
        if track_id is not None and e.track_id != track_id:
            continue
        if e.alert_fired:
            lines.append(
                f"[frame {e.frame_idx}] Track {e.track_id}: ALERT FIRED — "
                f"class={e.class_name} (id={e.class_id}), conf={e.det_conf:.2f}, auth={e.auth_score:.2f}"
            )
        else:
            reason = e.reason
            if reason == ViolationReason.SUPPRESSED_FAKE.value:
                lines.append(f"[frame {e.frame_idx}] Track {e.track_id}: suppressed (likely fake sign, auth={e.auth_score:.2f})")
            elif reason == ViolationReason.SUPPRESSED_COOLDOWN.value:
                lines.append(f"[frame {e.frame_idx}] Track {e.track_id}: suppressed (cooldown)")
            elif reason == ViolationReason.SUPPRESSED_LOW_CONF.value:
                lines.append(f"[frame {e.frame_idx}] Track {e.track_id}: suppressed (low confidence={e.det_conf:.2f})")
            elif reason == ViolationReason.SUPPRESSED_SHORT_DURATION.value:
                lines.append(f"[frame {e.frame_idx}] Track {e.track_id}: suppressed (insufficient consecutive frames)")
            elif reason == ViolationReason.NON_VIOLATION_SIGN.value:
                lines.append(f"[frame {e.frame_idx}] Track {e.track_id}: suppressed (non-violation sign: {e.class_name})")
            else:
                lines.append(f"[frame {e.frame_idx}] Track {e.track_id}: {reason}")
    return lines


def summary_stats(events: List[ViolationEvent]) -> dict:
    """Return counts of alerts fired vs suppressed by reason."""
    fired = sum(1 for e in events if e.alert_fired)
    by_reason = {}
    for e in events:
        if e.alert_fired:
            by_reason["fired"] = by_reason.get("fired", 0) + 1
        else:
            by_reason[e.reason] = by_reason.get(e.reason, 0) + 1
    return {"total_events": len(events), "alerts_fired": fired, "by_reason": by_reason}
