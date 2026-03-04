from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Track:
    track_id: int
    bbox: Tuple[float, float, float, float]
    age: int = 0
    hits: int = 0
    miss: int = 0
    label: int | None = None
    score: float = 0.0


class IOUTracker:
    def __init__(self, max_age: int = 15, iou_thresh: float = 0.3):
        self.max_age = max_age
        self.iou_thresh = iou_thresh
        self.tracks: List[Track] = []
        self.next_id = 1

    @staticmethod
    def iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
        xa1, ya1, xa2, ya2 = box_a
        xb1, yb1, xb2, yb2 = box_b
        inter_x1, inter_y1 = max(xa1, xb1), max(ya1, yb1)
        inter_x2, inter_y2 = min(xa2, xb2), min(ya2, yb2)
        inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
        area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
        area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
        denom = area_a + area_b - inter_area + 1e-6
        return inter_area / denom

    def update(self, detections: List[Tuple[float, float, float, float, float, int]]) -> List[Track]:
        # detections: list of (x1, y1, x2, y2, score, label)
        assigned = set()
        # Mark all tracks as missed initially
        for t in self.tracks:
            t.age += 1
            t.miss += 1

        for det in detections:
            box = det[:4]
            score = float(det[4])
            label = int(det[5])
            best_iou, best_idx = 0.0, -1
            for idx, trk in enumerate(self.tracks):
                if idx in assigned:
                    continue
                iou_val = self.iou(trk.bbox, box)
                if iou_val > best_iou:
                    best_iou, best_idx = iou_val, idx
            if best_iou >= self.iou_thresh and best_idx >= 0:
                trk = self.tracks[best_idx]
                trk.bbox = box  # type: ignore
                trk.score = score
                trk.label = label
                trk.hits += 1
                trk.miss = 0
                assigned.add(best_idx)
            else:
                self.tracks.append(
                    Track(track_id=self.next_id, bbox=box, age=0, hits=1, miss=0, label=label, score=score)
                )
                self.next_id += 1

        # Drop stale tracks
        self.tracks = [t for t in self.tracks if t.miss <= self.max_age]
        return self.tracks
