"""Detection-guided region proposals using Faster R-CNN ResNet-50 FPN v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.ops import nms
from torchvision.transforms.functional import to_tensor

from scene_understanding.config import DetectorConfig
from scene_understanding.utils import resolve_device


@dataclass
class Detection:
    """Single detected region with raw and padded bounding boxes."""

    box: tuple[int, int, int, int]
    padded_box: tuple[int, int, int, int]
    label: str
    label_id: int
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "box": list(self.box),
            "padded_box": list(self.padded_box),
            "label": self.label,
            "label_id": self.label_id,
            "score": round(self.score, 4),
        }


def compute_padded_box(
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    padding_ratio: float = 0.15,
) -> tuple[int, int, int, int]:
    """Expand a bounding box by fractional spatial padding delta and clamp to image bounds.

    Args:
        box: (x1, y1, x2, y2) coordinates in pixels.
        image_width: Full image width W.
        image_height: Full image height H.
        padding_ratio: Fractional padding delta applied to box width and height on each side.

    Returns:
        Clamped integer coordinates (x1, y1, x2, y2).
    """
    if padding_ratio < 0:
        raise ValueError(f"padding_ratio must be >= 0, got {padding_ratio}")
    x1, y1, x2, y2 = box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    pad_x = w * padding_ratio
    pad_y = h * padding_ratio

    px1 = max(0, int(round(x1 - pad_x)))
    py1 = max(0, int(round(y1 - pad_y)))
    px2 = min(image_width, int(round(x2 + pad_x)))
    py2 = min(image_height, int(round(y2 + pad_y)))

    if px2 <= px1:
        px2 = min(image_width, px1 + 1)
    if py2 <= py1:
        py2 = min(image_height, py1 + 1)
    return (px1, py1, px2, py2)


def crop_region(
    image: Image.Image,
    box: tuple[float, float, float, float],
    padding_ratio: float = 0.15,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop an image region with adaptive boundary padding delta."""
    padded = compute_padded_box(box, image.width, image.height, padding_ratio=padding_ratio)
    return image.crop(padded), padded


def filter_and_suppress_detections(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    categories: list[str],
    image_width: int,
    image_height: int,
    score_threshold: float = 0.55,
    cross_class_nms_iou: float = 0.65,
    min_box_area_ratio: float = 0.008,
    max_regions: int = 6,
    padding_ratio: float = 0.15,
) -> list[Detection]:
    """Filter raw detector outputs by score, area, cross-class NMS, and top-K limit."""
    if boxes.numel() == 0:
        return []

    boxes_f = boxes.detach().float().cpu()
    scores_f = scores.detach().float().cpu()
    labels_l = labels.detach().long().cpu()

    # 1. Confidence filtering
    keep_mask = scores_f >= score_threshold

    # 2. Minimum area filtering (avoids noisy tiny crops)
    img_area = float(max(1, image_width * image_height))
    widths = (boxes_f[:, 2] - boxes_f[:, 0]).clamp(min=0.0)
    heights = (boxes_f[:, 3] - boxes_f[:, 1]).clamp(min=0.0)
    area_ratios = (widths * heights) / img_area
    keep_mask = keep_mask & (area_ratios >= min_box_area_ratio)

    if not keep_mask.any():
        return []

    boxes_f = boxes_f[keep_mask]
    scores_f = scores_f[keep_mask]
    labels_l = labels_l[keep_mask]

    # 3. Class-agnostic cross-class NMS to eliminate overlapping duplicate proposals
    if 0.0 < cross_class_nms_iou < 1.0:
        keep_idx = nms(boxes_f, scores_f, cross_class_nms_iou)
    else:
        keep_idx = torch.argsort(scores_f, descending=True)

    # 4. Retain top-K salient regions
    if max_regions > 0:
        keep_idx = keep_idx[:max_regions]

    detections: list[Detection] = []
    for idx in keep_idx.tolist():
        x1, y1, x2, y2 = boxes_f[idx].tolist()
        clamped_box = (
            max(0, int(round(x1))),
            max(0, int(round(y1))),
            min(image_width, int(round(x2))),
            min(image_height, int(round(y2))),
        )
        padded_box = compute_padded_box(
            (x1, y1, x2, y2), image_width, image_height, padding_ratio=padding_ratio
        )
        lid = int(labels_l[idx].item())
        label_name = categories[lid] if 0 <= lid < len(categories) else f"class_{lid}"
        detections.append(
            Detection(
                box=clamped_box,
                padded_box=padded_box,
                label=label_name,
                label_id=lid,
                score=float(scores_f[idx].item()),
            )
        )
    return detections


class RegionDetector:
    """Faster R-CNN ResNet-50 FPN v2 detector with cross-class NMS and adaptive padding."""

    def __init__(self, config: DetectorConfig | None = None, device: str = "auto") -> None:
        self.config = config or DetectorConfig()
        self.device = resolve_device(device)
        self.weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.categories: list[str] = list(self.weights.meta["categories"])

        self.model = fasterrcnn_resnet50_fpn_v2(weights=self.weights)
        self.model.to(self.device)
        self.model.eval()

    @property
    def use_amp(self) -> bool:
        return self.config.precision == "fp16" and self.device.type == "cuda"

    @torch.inference_mode()
    def detect(self, image: Image.Image) -> list[Detection]:
        """Run detection on a single PIL image and return filtered top-K regions."""
        tensor = to_tensor(image.convert("RGB")).to(self.device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=self.use_amp):
            outputs = self.model([tensor])
        raw = outputs[0]
        return filter_and_suppress_detections(
            boxes=raw["boxes"],
            labels=raw["labels"],
            scores=raw["scores"],
            categories=self.categories,
            image_width=image.width,
            image_height=image.height,
            score_threshold=self.config.score_threshold,
            cross_class_nms_iou=self.config.cross_class_nms_iou,
            min_box_area_ratio=self.config.min_box_area_ratio,
            max_regions=self.config.max_regions,
            padding_ratio=self.config.padding_ratio,
        )

    def crop_detections(
        self,
        image: Image.Image,
        detections: list[Detection],
        padding_ratio: float | None = None,
    ) -> list[Image.Image]:
        """Crop padded RGB sub-images for each detection."""
        delta = self.config.padding_ratio if padding_ratio is None else padding_ratio
        crops: list[Image.Image] = []
        for det in detections:
            crop, padded = crop_region(image, det.box, padding_ratio=delta)
            det.padded_box = padded
            crops.append(crop)
        return crops

    @staticmethod
    def compute_iou(
        box_a: tuple[float, float, float, float],
        box_b: tuple[float, float, float, float],
    ) -> float:
        """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter_w = max(0.0, ix2 - ix1)
        inter_h = max(0.0, iy2 - iy1)
        inter = inter_w * inter_h
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return float(inter / union) if union > 0.0 else 0.0

    @staticmethod
    def summarize_detections(detections: list[Detection]) -> dict[str, Any]:
        """Return lightweight count/confidence summary statistics for a frame."""
        if not detections:
            return {"count": 0, "mean_score": 0.0, "classes": []}
        scores = [d.score for d in detections]
        return {
            "count": len(detections),
            "mean_score": round(float(np.mean(scores)), 4),
            "classes": [d.label for d in detections],
        }
