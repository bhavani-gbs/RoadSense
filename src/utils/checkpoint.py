import os
from typing import Any, Dict

import torch


def latest_checkpoint(ckpt_dir: str) -> str | None:
    if not os.path.isdir(ckpt_dir):
        return None
    candidates = [f for f in os.listdir(ckpt_dir) if f.endswith(".ckpt")]
    if not candidates:
        return None
    candidates.sort()
    return os.path.join(ckpt_dir, candidates[-1])


def save_checkpoint(
    state: Dict[str, Any],
    ckpt_dir: str,
    filename: str,
) -> str:
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, filename)
    torch.save(state, path)
    return path


def load_checkpoint(path: str, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location)
