import argparse
import json
import os
import sys
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

from data.datasets import BaseDetectionDataset, collate_fn  # noqa: E402
from eval.metrics import authenticity_metrics  # noqa: E402
from models.multitask_detector import MultitaskDetector  # noqa: E402
from utils.config import Config, load_yaml  # noqa: E402


def load_split(split_path: str) -> List[Dict]:
    with open(split_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model on validation set")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config).to_dict()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = load_yaml("configs/data_debug.yaml")  # fallback
    root = data_cfg["dataset"]["output_root"]
    splits_dir = os.path.join(root, "splits")
    test_samples = load_split(os.path.join(splits_dir, "val.json"))

    ds = BaseDetectionDataset(test_samples, image_size=cfg.get("image_size", 640), train=False)
    loader = DataLoader(ds, batch_size=cfg.get("batch_size", 4), shuffle=False, num_workers=cfg.get("num_workers", 2), collate_fn=collate_fn)

    num_classes = cfg.get("num_classes", 44)
    auth_dim = cfg.get("auth_dim", 128)
    model = MultitaskDetector(num_classes=num_classes, auth_dim=auth_dim, pretrained=False).to(device)
    weights = cfg.get("weights", "outputs/checkpoints/best.ckpt")
    if os.path.exists(weights):
        ckpt = torch.load(weights, map_location=device)
        model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()

    auth_scores: List[float] = []
    auth_labels: List[int] = []
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="eval"):
            images = [img.to(device) for img in images]
            detections, _ = model(images)
            for det, tgt in zip(detections, targets):
                auth = det.get("authenticity", [])
                labels = tgt.get("fake_flags", [])
                if len(auth) == 0 or len(labels) == 0:
                    continue
                n = min(len(auth), len(labels))
                auth_scores.extend(auth.cpu().tolist()[:n])
                auth_labels.extend([int(x) for x in labels[:n]])

    metrics = authenticity_metrics(auth_scores, auth_labels)
    out_path = cfg.get("logging", {}).get("csv_path", "outputs/metrics/eval_metrics.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("metric,value\n")
        for k, v in metrics.items():
            f.write(f"{k},{v}\n")
    print(metrics)


if __name__ == "__main__":
    main()
