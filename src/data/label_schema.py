"""
Unified label schema for ALP_Det: traffic signs, potholes, fake/counterfeit flags.
Deterministic class-id mapping and violation taxonomy.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# GTSDB class IDs 0-42 (43 classes); we use 0-indexed and reserve 43 for pothole
GTSDB_NUM_CLASSES = 43
POTHOLE_CLASS_ID = 43
NUM_SIGN_CLASSES = GTSDB_NUM_CLASSES
NUM_CLASSES_TOTAL = GTSDB_NUM_CLASSES + 1  # signs + pothole

# Deterministic name mapping (GTSDB standard)
GTSDB_ID_TO_NAME: Dict[int, str] = {
    0: "speed_limit_20",
    1: "speed_limit_30",
    2: "speed_limit_50",
    3: "speed_limit_60",
    4: "speed_limit_70",
    5: "speed_limit_80",
    6: "restriction_ends_80",
    7: "speed_limit_100",
    8: "speed_limit_120",
    9: "no_overtaking",
    10: "no_overtaking_trucks",
    11: "priority_next_intersection",
    12: "priority_road",
    13: "give_way",
    14: "stop",
    15: "no_traffic_both_ways",
    16: "no_trucks",
    17: "no_entry",
    18: "danger",
    19: "bend_left",
    20: "bend_right",
    21: "bend",
    22: "uneven_road",
    23: "slippery_road",
    24: "road_narrows",
    25: "construction",
    26: "traffic_signal",
    27: "pedestrian_crossing",
    28: "school_crossing",
    29: "cycles_crossing",
    30: "snow",
    31: "animals",
    32: "restriction_ends",
    33: "go_right",
    34: "go_left",
    35: "go_straight",
    36: "go_right_or_straight",
    37: "go_left_or_straight",
    38: "keep_right",
    39: "keep_left",
    40: "roundabout",
    41: "restriction_ends_overtaking",
    42: "restriction_ends_overtaking_trucks",
}
GTSDB_ID_TO_NAME[POTHOLE_CLASS_ID] = "pothole"

# Violation-relevant: classes that imply a violation if not obeyed
VIOLATION_SIGN_IDS: List[int] = [
    14,  # stop
    17,  # no_entry
    9, 10, 15, 16,  # no overtaking, no trucks
    0, 1, 2, 3, 4, 5, 7, 8,  # speed limits
]
# Alert category for taxonomy
VIOLATION_TAXONOMY: Dict[str, List[int]] = {
    "stop": [14],
    "no_entry": [17],
    "speed_limit": [0, 1, 2, 3, 4, 5, 7, 8],
    "prohibitory": [9, 10, 15, 16],
    "mandatory": list(range(33, 41)),
    "danger": [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
}


def get_class_name(class_id: int) -> str:
    return GTSDB_ID_TO_NAME.get(class_id, f"class_{class_id}")


def is_valid_class_id(class_id: int) -> bool:
    return 0 <= class_id < NUM_CLASSES_TOTAL


def is_pothole(class_id: int) -> bool:
    return class_id == POTHOLE_CLASS_ID


def is_violation_sign(class_id: int) -> bool:
    return class_id in VIOLATION_SIGN_IDS


def validate_boxes_labels_fake(
    boxes: List[List[float]],
    labels: List[int],
    fake_flags: List[float],
    image_size: Tuple[int, int] | None = None,
) -> Tuple[List[List[float]], List[int], List[float]]:
    """
    Validate and filter: malformed boxes, out-of-range labels, invalid fake_flags.
    Returns sanitized (boxes, labels, fake_flags) of same length.
    """
    out_boxes: List[List[float]] = []
    out_labels: List[int] = []
    out_fake: List[float] = []
    w_max = (image_size[0], image_size[1]) if image_size else (1e6, 1e6)
    n = min(len(boxes), len(labels), len(fake_flags) if fake_flags else len(boxes))
    fake_ext = list(fake_flags) if len(fake_flags) >= n else [0.0] * n
    for i in range(n):
        box = boxes[i]
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > w_max[0] or y2 > w_max[1]:
            continue
        label = int(labels[i])
        if not is_valid_class_id(label):
            continue
        fake = 1.0 if float(fake_ext[i]) >= 0.5 else 0.0
        out_boxes.append([x1, y1, x2, y2])
        out_labels.append(label)
        out_fake.append(fake)
    return out_boxes, out_labels, out_fake
