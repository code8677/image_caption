"""End-to-end multimodal scene understanding pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from scene_understanding.captioner import VisionCaptioner
from scene_understanding.config import PipelineConfig
from scene_understanding.detector import Detection, RegionDetector
from scene_understanding.utils import (
    cuda_timer,
    get_peak_memory_mb,
    load_image,
    reset_peak_memory,
    resolve_device,
    set_seed,
)


@dataclass
class RegionCaption:
    """Structured annotation for a single detected object region."""

    region_id: int
    box: tuple[int, int, int, int]
    padded_box: tuple[int, int, int, int]
    label: str
    score: float
    caption: str
    clip_score: float | None = None
    original_label: str | None = None
    label_refined: bool = False

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "region_id": self.region_id,
            "box": list(self.box),
            "padded_box": list(self.padded_box),
            "label": self.label,
            "score": round(self.score, 4),
            "caption": self.caption,
            "label_refined": self.label_refined,
        }
        if self.original_label is not None and self.original_label != self.label:
            data["original_label"] = self.original_label
        if self.clip_score is not None:
            data["clip_score"] = round(self.clip_score, 4)
        return data


@dataclass
class SceneResult:
    """Complete global + dense region scene understanding output."""

    source: str
    image_size: tuple[int, int]
    global_caption: str
    regions: list[RegionCaption] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    peak_vram_mb: float = 0.0
    model_name: str = ""
    precision: str = "fp16"
    num_beams: int = 3
    global_clip_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "image_size": {"width": self.image_size[0], "height": self.image_size[1]},
            "model_name": self.model_name,
            "precision": self.precision,
            "num_beams": self.num_beams,
            "global_caption": self.global_caption,
            "global_clip_score": (
                round(self.global_clip_score, 4) if self.global_clip_score is not None else None
            ),
            "num_regions": len(self.regions),
            "regions": [r.to_dict() for r in self.regions],
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "peak_vram_mb": round(self.peak_vram_mb, 1),
        }

    def format_text_report(self) -> str:
        """Human-readable summary for CLI output."""
        lines = [
            f"Source: {self.source} ({self.image_size[0]}x{self.image_size[1]})",
            f"Model : {self.model_name} | Precision: {self.precision} | Beams: {self.num_beams}",
            f"Global: {self.global_caption}",
        ]
        if self.global_clip_score is not None:
            lines.append(f"  Global CLIPScore: {self.global_clip_score:.4f}")
        lines.append(f"Regions ({len(self.regions)}):")
        for r in self.regions:
            clip_txt = f" | CLIP={r.clip_score:.3f}" if r.clip_score is not None else ""
            lines.append(
                f"  [{r.region_id}] {r.label} ({r.score:.2f}) box={r.box}{clip_txt} -> {r.caption}"
            )
        total = self.timings_ms.get("total", 0.0)
        lines.append(
            f"Latency: {total:.1f} ms "
            f"(global={self.timings_ms.get('global_caption', 0.0):.1f} ms, "
            f"detect={self.timings_ms.get('detection', 0.0):.1f} ms, "
            f"regions={self.timings_ms.get('region_caption', 0.0):.1f} ms) | "
            f"Peak VRAM: {self.peak_vram_mb:.1f} MiB"
        )
        return "\n".join(lines)


class SceneUnderstandingPipeline:
    """Combines ViT encoder-decoder global captioning with Faster R-CNN dense region captioning."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        captioner: VisionCaptioner | None = None,
        detector: RegionDetector | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        set_seed(self.config.seed)
        self.device = resolve_device(self.config.device)

        self.captioner = captioner or VisionCaptioner(self.config.captioner, device=str(self.device))
        self.detector = detector or RegionDetector(self.config.detector, device=str(self.device))
        self._clip_evaluator = None
        self._label_refiner = None

    def _get_clip_evaluator(self):
        if self._clip_evaluator is None:
            from scene_understanding.metrics import CLIPScoreEvaluator

            self._clip_evaluator = CLIPScoreEvaluator(
                model_name=self.config.evaluation.clip_model_name,
                device=str(self.device),
                weight=self.config.evaluation.clip_weight,
            )
        return self._clip_evaluator

    def _get_label_refiner(self):
        if self._label_refiner is None:
            from scene_understanding.relabel import CLIPLabelRefiner

            self._label_refiner = CLIPLabelRefiner(self._get_clip_evaluator())
        return self._label_refiner

    def analyze(
        self,
        source: str | Path | Image.Image,
        score_with_clip: bool = False,
        batched_regions: bool | None = None,
        num_beams: int | None = None,
        padding_ratio: float | None = None,
        clip_relabel: bool | None = None,
    ) -> tuple[SceneResult, Image.Image]:
        """Run full global + detection-guided dense region captioning on one image."""
        source_label = "<PIL.Image>" if isinstance(source, Image.Image) else str(source)
        image = load_image(source)

        reset_peak_memory(self.device)
        timings: dict[str, float] = {}

        with cuda_timer(self.device) as t_total:
            # 1. Global scene captioning
            with cuda_timer(self.device) as t_global:
                global_caption = self.captioner.caption_image(image, num_beams=num_beams)
            timings["global_caption"] = t_global["ms"]

            # 2. Region proposal detection
            with cuda_timer(self.device) as t_det:
                detections: list[Detection] = self.detector.detect(image)
                crops = self.detector.crop_detections(
                    image, detections, padding_ratio=padding_ratio
                )
            timings["detection"] = t_det["ms"]

            # 3. Dense region captioning
            with cuda_timer(self.device) as t_reg:
                region_captions = self.captioner.caption_regions(
                    crops,
                    batched=batched_regions,
                    num_beams=num_beams,
                )
            timings["region_caption"] = t_reg["ms"]

        timings["total"] = t_total["ms"]
        peak_vram = get_peak_memory_mb(self.device)

        global_clip: float | None = None
        region_clips: list[float | None] = [None] * len(detections)

        if score_with_clip:
            clip_eval = self._get_clip_evaluator()
            all_imgs = [image] + crops
            all_caps = [global_caption] + region_captions
            clip_out = clip_eval.score_pairs(all_imgs, all_caps, batch_size=32)
            per_sample = clip_out["per_sample"]
            global_clip = per_sample[0]
            region_clips = per_sample[1:]

        do_relabel = self.config.detector.clip_relabel if clip_relabel is None else clip_relabel
        refined_info: list[dict[str, object]] = [
            {"label": d.label, "original_label": d.label, "refined": False}
            for d in detections
        ]
        if do_relabel and detections:
            from scene_understanding.detector import crop_region

            # Use tight boxes (delta=0.0) for label verification so neighboring
            # objects don't pollute CLIP's class similarity scores.
            tight_crops = [crop_region(image, d.box, padding_ratio=0.0)[0] for d in detections]
            refiner = self._get_label_refiner()
            refined_info = refiner.refine_detections(
                crops=tight_crops,
                labels=[d.label for d in detections],
                scores=[d.score for d in detections],
            )

        regions = [
            RegionCaption(
                region_id=idx + 1,
                box=det.box,
                padded_box=det.padded_box,
                label=str(rinfo["label"]),
                score=det.score,
                caption=cap,
                clip_score=clip_s,
                original_label=str(rinfo["original_label"]),
                label_refined=bool(rinfo["refined"]),
            )
            for idx, (det, cap, clip_s, rinfo) in enumerate(
                zip(detections, region_captions, region_clips, refined_info)
            )
        ]

        result = SceneResult(
            source=source_label,
            image_size=image.size,
            global_caption=global_caption,
            regions=regions,
            timings_ms=timings,
            peak_vram_mb=peak_vram,
            model_name=self.config.captioner.model_name,
            precision=self.config.captioner.precision,
            num_beams=self.config.captioner.num_beams if num_beams is None else num_beams,
            global_clip_score=global_clip,
        )
        return result, image
