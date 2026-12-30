"""Configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

PrecisionMode = Literal["fp32", "fp16"]


@dataclass
class CaptionConfig:
    """Configuration for the Vision-Encoder-Decoder captioning model."""

    model_name: str = "nlpconnect/vit-gpt2-image-captioning"
    precision: PrecisionMode = "fp16"
    max_new_tokens: int = 32
    num_beams: int = 3
    repetition_penalty: float = 1.2
    length_penalty: float = 1.0
    early_stopping: bool = True
    batched_regions: bool = True
    region_batch_size: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DetectorConfig:
    """Configuration for Faster R-CNN ResNet-50 FPN v2 region proposal detector."""

    model_name: str = "fasterrcnn_resnet50_fpn_v2"
    score_threshold: float = 0.55
    max_regions: int = 6
    cross_class_nms_iou: float = 0.65
    min_box_area_ratio: float = 0.003
    padding_ratio: float = 0.15
    precision: PrecisionMode = "fp16"
    clip_relabel: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalConfig:
    """Configuration for Flickr8k benchmarking and metric evaluation."""

    dataset_name: str = "jxie/flickr8k"
    data_dir: str = "data/flickr8k"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    clip_weight: float = 2.5
    eval_batch_size: int = 16
    clip_batch_size: int = 64
    max_eval_samples: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingConfig:
    """Configuration for task-specific fine-tuning on Flickr8k train split."""

    output_dir: str = "checkpoints/vit-gpt2-flickr8k"
    epochs: int = 3
    batch_size: int = 16
    grad_accum_steps: int = 2
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_label_length: int = 36
    use_amp: bool = True
    num_workers: int = 0
    captions_per_image: int = 5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating all pipeline components."""

    seed: int = 42
    device: str = "auto"
    captioner: CaptionConfig = field(default_factory=CaptionConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)
        return out

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(
            seed=raw.get("seed", 42),
            device=raw.get("device", "auto"),
            captioner=CaptionConfig(**raw.get("captioner", {})),
            detector=DetectorConfig(**raw.get("detector", {})),
            evaluation=EvalConfig(**raw.get("evaluation", {})),
            training=TrainingConfig(**raw.get("training", {})),
        )
