from typing import Dict, List

import numpy as np
from sklearn import metrics


def detection_precision_recall(preds: List[int], targets: List[int]) -> Dict[str, float]:
    if not preds and not targets:
        return {"precision": 0.0, "recall": 0.0}
    tp = sum(1 for p, t in zip(preds, targets) if p == t)
    precision = tp / max(1, len(preds))
    recall = tp / max(1, len(targets))
    return {"precision": precision, "recall": recall}


def authenticity_metrics(scores: List[float], labels: List[int]) -> Dict[str, float]:
    if not scores:
        return {"auroc": 0.0, "f1": 0.0, "ece": 0.0}
    try:
        auroc = metrics.roc_auc_score(labels, scores)
        auroc = float(auroc) if not np.isnan(auroc) else 0.5
    except (ValueError, IndexError):
        auroc = 0.5  # single class or invalid
    preds = [1 if s >= 0.5 else 0 for s in scores]
    f1 = float(metrics.f1_score(labels, preds, zero_division=0))
    ece = expected_calibration_error(scores, labels)
    return {"auroc": auroc, "f1": f1, "ece": float(ece)}


def expected_calibration_error(scores: List[float], labels: List[int], n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    scores_np, labels_np = np.array(scores), np.array(labels)
    ece = 0.0
    for i in range(n_bins):
        mask = (scores_np > bins[i]) & (scores_np <= bins[i + 1])
        if not mask.any():
            continue
        bin_conf = scores_np[mask].mean()
        bin_acc = labels_np[mask].mean()
        ece += np.abs(bin_acc - bin_conf) * mask.mean()
    return float(ece)
