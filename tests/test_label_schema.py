"""Tests for unified label schema and validation."""
import pytest

from data.label_schema import (
    GTSDB_NUM_CLASSES,
    NUM_CLASSES_TOTAL,
    POTHOLE_CLASS_ID,
    get_class_name,
    is_pothole,
    is_valid_class_id,
    is_violation_sign,
    validate_boxes_labels_fake,
)


def test_num_classes():
    assert GTSDB_NUM_CLASSES == 43
    assert NUM_CLASSES_TOTAL == 44
    assert POTHOLE_CLASS_ID == 43


def test_get_class_name():
    assert get_class_name(0) == "speed_limit_20"
    assert get_class_name(14) == "stop"
    assert get_class_name(43) == "pothole"
    assert "class_99" in get_class_name(99)


def test_is_valid_class_id():
    assert is_valid_class_id(0) is True
    assert is_valid_class_id(42) is True
    assert is_valid_class_id(43) is True
    assert is_valid_class_id(44) is False
    assert is_valid_class_id(-1) is False


def test_is_pothole():
    assert is_pothole(43) is True
    assert is_pothole(0) is False


def test_is_violation_sign():
    assert is_violation_sign(14) is True   # stop
    assert is_violation_sign(17) is True   # no_entry
    assert is_violation_sign(0) is True    # speed limit
    assert is_violation_sign(18) is False  # danger (generic)


def test_validate_boxes_labels_fake():
    boxes = [[10, 10, 50, 50], [0, 0, 0, 0], [20, 20, 60, 80]]
    labels = [0, 1, 2]
    fake_flags = [0.0, 1.0, 0.0]
    out_b, out_l, out_f = validate_boxes_labels_fake(boxes, labels, fake_flags)
    assert len(out_b) == 2  # invalid box (0,0,0,0) and invalid label filtered
    assert out_b[0] == [10, 10, 50, 50]
    assert out_b[1] == [20, 20, 60, 80]
    assert out_l == [0, 2]
    assert out_f == [0.0, 0.0]
