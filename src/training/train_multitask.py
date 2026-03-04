import argparse
import csv
import os
import random
import sys
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

from data.datasets import BaseDetectionDataset, collate_fn  # noqa: E402
from models.multitask_detector import MultitaskDetector  # noqa: E402
from utils.checkpoint import latest_checkpoint, load_checkpoint, save_checkpoint  # noqa: E402
from utils.config import Config, ensure_dir, load_yaml  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(split_path: str) -> List[Dict]:
    import json

    with open(split_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_dataloaders(cfg: Dict, device: torch.device):
    data_cfg = cfg["data"]
    root = load_yaml(data_cfg["config"])["dataset"]["output_root"]
    splits_dir = os.path.join(root, "splits")
    train_samples = load_split(os.path.join(splits_dir, "train.json"))
    val_samples = load_split(os.path.join(splits_dir, "val.json"))

    train_ds = BaseDetectionDataset(train_samples, image_size=data_cfg.get("image_size", 640), train=True)
    val_ds = BaseDetectionDataset(val_samples, image_size=data_cfg.get("image_size", 640), train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg.get("batch_size", 4),
        shuffle=True,
        num_workers=data_cfg.get("num_workers", 2),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=data_cfg.get("batch_size", 4),
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 2),
        collate_fn=collate_fn,
    )
    return train_loader, val_loader


def train_one_epoch(model, loader, optimizer, device, grad_clip: float | None = None) -> Dict[str, float]:
    model.train()
    running = {}
    for images, targets in tqdm(loader, desc="train"):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
        optimizer.zero_grad()
        try:
            losses, _ = model(images, targets)
        except KeyError:
            # Skip rare batches with invalid proposals/targets
            continue
        loss = sum(losses.values())
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        for k, v in losses.items():
            running[k] = running.get(k, 0.0) + float(v.detach())
    for k in running:
        running[k] /= max(1, len(loader))
    running["loss_total"] = sum(running.values())
    return running


def validate(model, loader, device) -> Dict[str, float]:
    model.eval()
    det_counts = []
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="val"):
            images = [img.to(device) for img in images]
            detections, _ = model(images)
            batch_counts = [len(det.get("boxes", [])) for det in detections]  # type: ignore
            det_counts.extend(batch_counts)
    return {"avg_detections": float(np.mean(det_counts)) if det_counts else 0.0}


def write_csv(path: str, row: Dict[str, float]) -> None:
    ensure_dir(os.path.dirname(path))
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multitask detector with authenticity gating")
    parser.add_argument("--config", type=str, default="configs/train_debug.yaml")
    args = parser.parse_args()

    cfg = Config.from_yaml(args.config).to_dict()
    seed_everything(cfg.get("experiment", {}).get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = build_dataloaders(cfg, device)
    model_cfg = cfg.get("model", {})
    model = MultitaskDetector(
        num_classes=model_cfg.get("num_classes", 50),
        auth_dim=model_cfg.get("authenticity_head_dim", 128),
        pretrained=model_cfg.get("pretrained", True),
    ).to(device)

    optim_cfg = cfg.get("optimizer", {})
    if optim_cfg.get("type", "adamw").lower() == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=optim_cfg.get("lr", 5e-4),
            weight_decay=optim_cfg.get("weight_decay", 1e-2),
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=optim_cfg.get("lr", 1e-3))

    sched_cfg = cfg.get("scheduler", {})
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.get("train", {}).get("epochs", 1))

    ckpt_dir = os.path.join(cfg.get("experiment", {}).get("output_dir", "outputs"), "checkpoints")
    start_epoch = 0
    best_metric = -1e9

    if cfg.get("checkpointing", {}).get("resume", True):
        latest = latest_checkpoint(ckpt_dir)
        if latest:
            state = load_checkpoint(latest, map_location=device)
            ckpt_model = state["model"]
            # Drop head weights if shape mismatch (e.g. num_classes changed)
            model_sd = model.state_dict()
            filtered = {k: v for k, v in ckpt_model.items() if k in model_sd and model_sd[k].shape == v.shape}
            model.load_state_dict(filtered, strict=False)
            if len(filtered) < len(ckpt_model):
                print(f"Resume: loaded {len(filtered)}/{len(ckpt_model)} keys (head re-initialized); starting from epoch 0")
                start_epoch = 0
            else:
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                start_epoch = int(state.get("epoch", 0)) + 1
                best_metric = float(state.get("best_metric", best_metric))
            print(f"Resumed from {latest} at epoch {start_epoch}")

    metrics_csv = cfg.get("logging", {}).get("csv_path", "outputs/metrics/train_metrics.csv")
    ensure_dir(os.path.dirname(metrics_csv))

    epochs = cfg.get("train", {}).get("epochs", 1)
    grad_clip = cfg.get("train", {}).get("grad_clip_norm", None)
    for epoch in range(start_epoch, epochs):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, grad_clip=grad_clip)
        val_metrics = validate(model, val_loader, device)
        scheduler.step()

        row = {"epoch": epoch, **train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}, "lr": scheduler.get_last_lr()[0]}
        write_csv(metrics_csv, row)
        print(f"Epoch {epoch}: {row}")

        metric_for_ckpt = val_metrics.get("avg_detections", 0.0)
        ckpt_state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_metric": best_metric,
            "config": cfg,
        }
        save_checkpoint(ckpt_state, ckpt_dir, "last.ckpt")
        if metric_for_ckpt > best_metric:
            best_metric = metric_for_ckpt
            save_checkpoint(ckpt_state, ckpt_dir, "best.ckpt")


if __name__ == "__main__":
    main()
