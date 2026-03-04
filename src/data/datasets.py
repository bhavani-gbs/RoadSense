import os
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from .transforms import get_train_transforms, get_val_transforms, map_bboxes


class BaseDetectionDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]], image_size: int, train: bool = True):
        self.samples = samples
        self.image_size = image_size
        self.transforms = get_train_transforms(image_size) if train else get_val_transforms(image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")
        boxes = sample["boxes"]  # list of [x1,y1,x2,y2]
        labels = sample["labels"]
        fake_flags = sample.get("fake_flags", [0] * len(labels))
        bboxes, labels, fake_flags = map_bboxes(boxes, labels, fake_flags)
        transformed = self.transforms(image=np.array(image), bboxes=bboxes, class_labels=labels, fake_flags=fake_flags)
        img_tensor = transformed["image"]
        targets = {
            "boxes": torch.tensor(transformed["bboxes"], dtype=torch.float32),
            "labels": torch.tensor(transformed["class_labels"], dtype=torch.int64),
            "fake_flags": torch.tensor(transformed["fake_flags"], dtype=torch.float32),
            "image_id": torch.tensor([idx]),
        }
        return img_tensor, targets


def load_samples_from_dir(image_dir: str, label_stub: str, limit: int | None = None) -> List[Dict[str, Any]]:
    # Placeholder: expects pre-parsed annotations stored as .npz with boxes/labels
    samples: List[Dict[str, Any]] = []
    for fname in os.listdir(image_dir)[: limit or None]:
        if not fname.lower().endswith((".jpg", ".png")):
            continue
        img_path = os.path.join(image_dir, fname)
        ann_path = os.path.join(label_stub, os.path.splitext(fname)[0] + ".npz")
        if not os.path.exists(ann_path):
            continue
        data = np.load(ann_path, allow_pickle=True)
        samples.append(
            {
                "path": img_path,
                "boxes": data["boxes"].tolist(),
                "labels": data["labels"].tolist(),
                "fake_flags": data.get("fake_flags", np.zeros(len(data["labels"]))).tolist(),
            }
        )
    return samples


def synthesize_fake_sign(image: Image.Image, rng: np.random.Generator | None = None) -> Image.Image:
    """Stronger fake-sign synthesis: color/contrast, print noise, warp, sticker overlay."""
    rng = rng or np.random.default_rng()
    img = image.copy()
    # Color/contrast (counterfeit print look)
    img = ImageEnhance.Color(img).enhance(float(rng.uniform(0.5, 0.75)))
    img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(1.2, 1.5)))
    w, h = img.size
    # Print-artifact noise
    arr = np.array(img)
    noise = rng.integers(-25, 26, arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    # Geometric warp (mild perspective)
    if rng.random() < 0.4 and w > 20 and h > 20:
        dx = float(rng.uniform(-0.05, 0.05))
        dy = float(rng.uniform(-0.05, 0.05))
        quad = (dx * w, dy * h, (1 - dx) * w, dy * h, (1 - dx) * w, (1 - dy) * h, dx * w, (1 - dy) * h)
        resample = getattr(Image, "Resampling", Image).BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
        img = img.transform(img.size, Image.QUAD, quad, resample)
    # Sticker/overlay simulation (hard negative)
    overlay = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    for _ in range(rng.integers(2, 5)):
        cx, cy = int(rng.integers(0, max(1, w))), int(rng.integers(0, max(1, h)))
        rw, rh = int(rng.integers(max(1, w // 8), max(2, w // 4))), int(rng.integers(max(1, h // 8), max(2, h // 4)))
        alpha = int(rng.integers(60, 120))
        sticker = Image.new("RGBA", (rw, rh), (255, 0, 0, alpha))
        overlay.paste(sticker, (max(0, cx - rw // 2), max(0, cy - rh // 2)), sticker)
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return img


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
