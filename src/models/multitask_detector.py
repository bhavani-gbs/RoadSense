from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import FasterRCNN, fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign


class MultitaskDetector(nn.Module):
    """Faster R-CNN with an auxiliary authenticity head fed by ROI features."""

    def __init__(self, num_classes: int, auth_dim: int = 128, pretrained: bool = True):
        super().__init__()
        base: FasterRCNN = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT" if pretrained else None)
        in_feats = base.roi_heads.box_predictor.cls_score.in_features
        base.roi_heads.box_predictor = FastRCNNPredictor(in_feats, num_classes)
        self.detector = base

        # Authenticity head operating on ROI pooled features
        self.auth_pool = MultiScaleRoIAlign(
            featmap_names=self.detector.roi_heads.box_roi_pool.featmap_names,
            output_size=self.detector.roi_heads.box_roi_pool.output_size,
            sampling_ratio=self.detector.roi_heads.box_roi_pool.sampling_ratio,
        )
        self.auth_head = nn.Sequential(nn.Flatten(), nn.Linear(in_feats, auth_dim), nn.ReLU(), nn.Linear(auth_dim, 1))

    def forward(
        self, images: List[torch.Tensor], targets: List[Dict[str, Any]] | None = None
    ) -> Tuple[List[Dict[str, Any]] | Dict[str, torch.Tensor], Dict[str, torch.Tensor] | None]:
        if self.training and targets is None:
            raise ValueError("Targets required in training mode")

        # Transform/normalize via detector's internal transform
        orig_sizes = [img.shape[-2:] for img in images]
        images_transformed, targets = self.detector.transform(images, targets)

        features = self.detector.backbone(images_transformed.tensors)
        proposals, proposal_losses = self.detector.rpn(images_transformed, features, targets)
        detections, detector_losses = self.detector.roi_heads(features, proposals, images_transformed.image_sizes, targets)
        detections = self.detector.transform.postprocess(detections, images_transformed.image_sizes, orig_sizes)

        losses = {}
        if self.training:
            losses.update(detector_losses)
            losses.update(proposal_losses)

        # Authenticity branch
        auth_logits_list: List[torch.Tensor] = []
        auth_targets: List[torch.Tensor] = []
        if self.training and targets is not None:
            roi_boxes = [t["boxes"] for t in targets]
            pooled = self.auth_pool(features, roi_boxes, images_transformed.image_sizes)
            auth_feats = self.detector.roi_heads.box_head(pooled)
            auth_logits = self.auth_head(auth_feats)
            auth_logits_list.append(auth_logits)
            fake_flags = [t.get("fake_flags", torch.zeros(len(t["boxes"]), device=auth_logits.device)) for t in targets]
            auth_targets.append(torch.cat(fake_flags).unsqueeze(1))
            if auth_targets:
                loss_auth = F.binary_cross_entropy_with_logits(torch.cat(auth_logits_list), torch.cat(auth_targets))
                losses["loss_auth"] = loss_auth
        else:
            # Inference: evaluate authenticity on predicted boxes per image
            for img_idx, det in enumerate(detections):
                if det.get("boxes") is None or len(det["boxes"]) == 0:
                    det["authenticity"] = torch.empty(0)
                    continue
                pooled = self.auth_pool(features, [det["boxes"]], images_transformed.image_sizes)
                auth_feats = self.detector.roi_heads.box_head(pooled)
                auth_logits = self.auth_head(auth_feats).squeeze(1)
                det["authenticity"] = torch.sigmoid(auth_logits)
                detections[img_idx] = det

        if self.training:
            return losses, None
        return detections, losses
