"""Multimodal Scene Understanding via ViT Global & Detection-Guided Dense Region Captioning."""

from scene_understanding.config import (
    CaptionConfig,
    DetectorConfig,
    EvalConfig,
    PipelineConfig,
    TrainingConfig,
)
from scene_understanding.pipeline import RegionCaption, SceneResult, SceneUnderstandingPipeline

__version__ = "1.0.0"

__all__ = [
    "CaptionConfig",
    "DetectorConfig",
    "EvalConfig",
    "PipelineConfig",
    "TrainingConfig",
    "RegionCaption",
    "SceneResult",
    "SceneUnderstandingPipeline",
]
