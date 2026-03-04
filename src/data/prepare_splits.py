"""
Prepare train/val/test splits with optional GTSDB integration and fake-sign synthesis.
Uses unified label schema and validation.
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

from data.label_schema import (  # noqa: E402
    GTSDB_NUM_CLASSES,
    NUM_CLASSES_TOTAL,
    validate_boxes_labels_fake,
)
from data.datasets import synthesize_fake_sign  # noqa: E402
from utils.config import Config, ensure_dir, load_yaml  # noqa: E402


def load_gtsdb_gt(gt_path: str, image_dir: str) -> List[Dict[str, Any]]:
    """Parse GTSDB gt.txt (format: filename;x1;y1;x2;y2;classid) and group by image."""
    by_image: Dict[str, List[Dict]] = defaultdict(list)
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(";")
            if len(parts) != 6:
                continue
            fname, x1, y1, x2, y2, cid = parts
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cid = int(cid)
            if not (0 <= cid < GTSDB_NUM_CLASSES):
                continue
            by_image[fname].append({"box": [x1, y1, x2, y2], "label": cid})
    samples = []
    for fname, anns in by_image.items():
        img_path = os.path.join(image_dir, fname)
        if not os.path.isfile(img_path):
            continue
        boxes = [a["box"] for a in anns]
        labels = [a["label"] for a in anns]
        fake_flags = [0.0] * len(labels)
        boxes, labels, fake_flags = validate_boxes_labels_fake(boxes, labels, fake_flags)
        if not boxes:
            continue
        samples.append({"path": img_path, "boxes": boxes, "labels": labels, "fake_flags": fake_flags})
    return samples


def load_images_labels_npz(image_dir: str, label_dir: str, limit: int | None) -> List[Dict[str, Any]]:
    """Load samples from image_dir + label_dir (one .npz per image)."""
    samples: List[Dict[str, Any]] = []
    fnames = sorted(f for f in os.listdir(image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".ppm")))
    if limit:
        fnames = fnames[:limit]
    for fname in fnames:
        img_path = os.path.join(image_dir, fname)
        base = os.path.splitext(fname)[0]
        ann_path = os.path.join(label_dir, base + ".npz")
        if not os.path.isfile(ann_path):
            continue
        try:
            ann = np.load(ann_path, allow_pickle=True)
            boxes = ann["boxes"].tolist()
            labels = ann["labels"].tolist()
            fake_flags = ann.get("fake_flags", np.zeros(len(labels))).tolist()
        except Exception:
            continue
        boxes, labels, fake_flags = validate_boxes_labels_fake(boxes, labels, fake_flags)
        if not boxes:
            continue
        samples.append({"path": img_path, "boxes": boxes, "labels": labels, "fake_flags": fake_flags})
    return samples


def build_fake_variants(image_path: str, max_per_real: int, out_dir: str, seed: int) -> List[str]:
    """Create fake-sign variants; return list of saved image paths."""
    if not os.path.isfile(image_path):
        return []
    img = Image.open(image_path).convert("RGB")
    variants = []
    for i in range(max_per_real):
        rng = np.random.default_rng(seed + i + hash(image_path) % 10000)
        fake_img = synthesize_fake_sign(img, rng)
        base = os.path.splitext(os.path.basename(image_path))[0]
        fake_fname = f"fake_{base}_{i}.png"
        fake_path = os.path.join(out_dir, fake_fname)
        ensure_dir(out_dir)
        fake_img.save(fake_path)
        variants.append(fake_path)
    return variants


def split_samples(
    samples: List[Dict[str, Any]], ratios: Dict[str, float], seed: int
) -> Dict[str, List[Dict[str, Any]]]:
    random.Random(seed).shuffle(samples)
    n = len(samples)
    train_end = int(n * ratios.get("train", 0.7))
    val_end = train_end + int(n * ratios.get("val", 0.15))
    return {
        "train": samples[:train_end],
        "val": samples[train_end:val_end],
        "test": samples[val_end:],
    }


def save_split(split: Dict[str, List[Dict[str, Any]]], out_dir: str) -> None:
    ensure_dir(out_dir)
    for name, items in split.items():
        path = os.path.join(out_dir, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dataset splits with fake sign augmentation.")
    parser.add_argument("--config", type=str, default="configs/data_debug.yaml")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config).to_dict()
    output_root = cfg["dataset"]["output_root"]
    debug_subset = cfg["dataset"].get("debug_subset")
    seed = int(cfg["dataset"].get("fake_seed", 13))
    max_fake = cfg.get("fake_signs", {}).get("max_per_real", 1)
    ratios = cfg.get("splits", {"train": 0.7, "val": 0.15, "test": 0.15})
    use_gtsdb = cfg.get("dataset", {}).get("use_gtsdb", False)
    gtsdb_root = cfg.get("dataset", {}).get("gtsdb_root") or os.path.join(output_root, "raw", "gtsdb")

    samples: List[Dict[str, Any]] = []

    if use_gtsdb:
        gt_path = os.path.join(gtsdb_root, "TrainIJCNN2013", "TrainIJCNN2013", "gt.txt")
        image_dir = os.path.join(gtsdb_root, "TrainIJCNN2013", "TrainIJCNN2013")
        if os.path.isfile(gt_path) and os.path.isdir(image_dir):
            gtsdb_samples = load_gtsdb_gt(gt_path, image_dir)
            if debug_subset:
                gtsdb_samples = gtsdb_samples[: debug_subset]
            samples.extend(gtsdb_samples)
            fake_out_dir = os.path.join(output_root, "raw", "gtsdb_fake")
            for s in gtsdb_samples:
                for fake_path in build_fake_variants(s["path"], max_fake, fake_out_dir, seed + hash(s["path"]) % 1000):
                    samples.append({
                        "path": fake_path,
                        "boxes": s["boxes"],
                        "labels": s["labels"],
                        "fake_flags": [1.0] * len(s["labels"]),
                    })

    image_dir = os.path.join(output_root, "raw", "images")
    label_dir = os.path.join(output_root, "raw", "labels")
    if os.path.isdir(image_dir) and os.path.isdir(label_dir):
        npz_samples = load_images_labels_npz(image_dir, label_dir, debug_subset)
        for s in npz_samples:
            samples.append(s)
            for fake_path in build_fake_variants(s["path"], max_fake, image_dir, seed + hash(s["path"]) % 1000):
                samples.append({
                    "path": fake_path,
                    "boxes": s["boxes"],
                    "labels": s["labels"],
                    "fake_flags": [1.0] * len(s["labels"]),
                })

    if not samples:
        raise SystemExit(
            "No samples found. Set dataset.use_gtsdb in config and ensure GTSDB gt.txt + images exist, "
            "or provide data/raw/images and data/raw/labels (npz)."
        )

    split = split_samples(samples, ratios, seed)
    out_dir = os.path.join(output_root, "splits")
    save_split(split, out_dir)
    print(f"Prepared splits at {out_dir}: train={len(split['train'])}, val={len(split['val'])}, test={len(split['test'])} (num_classes={NUM_CLASSES_TOTAL})")


if __name__ == "__main__":
    main()
