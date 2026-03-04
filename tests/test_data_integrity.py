"""Dataset integrity: split files exist and samples have valid structure."""
import json
import os
import pytest


def _splits_dir():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    return os.path.join(root, "data", "splits")


def test_splits_exist():
    d = _splits_dir()
    for name in ("train", "val", "test"):
        path = os.path.join(d, f"{name}.json")
        assert os.path.isfile(path), f"Missing {path}"


def test_splits_valid_structure():
    d = _splits_dir()
    for name in ("train", "val", "test"):
        path = os.path.join(d, f"{name}.json")
        with open(path, "r", encoding="utf-8") as f:
            samples = json.load(f)
        assert isinstance(samples, list), f"{name}.json should be a list"
        for i, s in enumerate(samples):
            assert "path" in s and "boxes" in s and "labels" in s, f"{name}[{i}] missing path/boxes/labels"
            assert len(s["boxes"]) == len(s["labels"]), f"{name}[{i}] boxes/labels length mismatch"
            fake = s.get("fake_flags", [])
            if fake:
                assert len(fake) == len(s["labels"]), f"{name}[{i}] fake_flags length mismatch"
