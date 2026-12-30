"""Vision-Transformer Encoder-Decoder captioner (ViT-GPT2 and BLIP backbones)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoTokenizer,
    BlipForConditionalGeneration,
    BlipProcessor,
    VisionEncoderDecoderModel,
)

from scene_understanding.config import CaptionConfig
from scene_understanding.utils import resolve_device

_MULTISPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:])")
_SPACE_BEFORE_APOS_RE = re.compile(r"\s+('(?:s|t|re|ve|ll|d|m))\b", re.IGNORECASE)


def clean_caption(text: str) -> str:
    """Normalize whitespace, detokenize PTB punctuation (' .' -> '.'), and strip artifacts."""
    cleaned = _MULTISPACE_RE.sub(" ", text).strip()
    if cleaned.startswith("."):
        cleaned = cleaned.lstrip(". ").strip()
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    cleaned = _SPACE_BEFORE_APOS_RE.sub(r"\1", cleaned)
    return cleaned


def _is_blip_model(model_name_or_path: str) -> bool:
    name_lower = model_name_or_path.lower()
    if "blip" in name_lower:
        return True
    p = Path(model_name_or_path)
    if p.exists():
        try:
            cfg = AutoConfig.from_pretrained(str(p))
            return getattr(cfg, "model_type", "") == "blip"
        except Exception:
            return False
    return False


class VisionCaptioner:
    """Unified wrapper for autoregressive ViT encoder-decoder captioning models.

    Supports:
      - VisionEncoderDecoderModel (e.g., ``nlpconnect/vit-gpt2-image-captioning``
        or local fine-tuned checkpoints)
      - BlipForConditionalGeneration (e.g., ``Salesforce/blip-image-captioning-base``)
    """

    def __init__(self, config: CaptionConfig | None = None, device: str = "auto") -> None:
        self.config = config or CaptionConfig()
        self.device = resolve_device(device)
        self.is_blip = _is_blip_model(self.config.model_name)

        self.dtype = (
            torch.float16
            if (self.config.precision == "fp16" and self.device.type == "cuda")
            else torch.float32
        )

        if self.is_blip:
            self.processor = BlipProcessor.from_pretrained(self.config.model_name)
            self.model = BlipForConditionalGeneration.from_pretrained(
                self.config.model_name,
                dtype=self.dtype,
            )
            self.tokenizer = self.processor.tokenizer
        else:
            self.image_processor = AutoImageProcessor.from_pretrained(self.config.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = VisionEncoderDecoderModel.from_pretrained(
                self.config.model_name,
                dtype=self.dtype,
            )
            if self.model.config.pad_token_id is None:
                self.model.config.pad_token_id = self.tokenizer.pad_token_id
            if self.model.config.decoder_start_token_id is None:
                self.model.config.decoder_start_token_id = (
                    self.tokenizer.bos_token_id
                    if self.tokenizer.bos_token_id is not None
                    else self.tokenizer.cls_token_id
                )

        self.model.to(self.device)
        self.model.eval()

    def _build_gen_kwargs(
        self,
        num_beams: int | None = None,
        max_new_tokens: int | None = None,
        repetition_penalty: float | None = None,
        length_penalty: float | None = None,
    ) -> dict[str, object]:
        beams = self.config.num_beams if num_beams is None else num_beams
        max_tok = self.config.max_new_tokens if max_new_tokens is None else max_new_tokens
        rep_pen = (
            self.config.repetition_penalty if repetition_penalty is None else repetition_penalty
        )
        len_pen = self.config.length_penalty if length_penalty is None else length_penalty

        kwargs: dict[str, object] = {
            "max_new_tokens": int(max_tok),
            "num_beams": int(beams),
            "do_sample": False,
        }
        if rep_pen is not None and rep_pen != 1.0:
            kwargs["repetition_penalty"] = float(rep_pen)
        if beams > 1:
            kwargs["early_stopping"] = bool(self.config.early_stopping)
            if len_pen != 1.0:
                kwargs["length_penalty"] = float(len_pen)
        return kwargs

    @torch.inference_mode()
    def caption_batch(
        self,
        images: Sequence[Image.Image],
        num_beams: int | None = None,
        max_new_tokens: int | None = None,
        repetition_penalty: float | None = None,
        length_penalty: float | None = None,
        batch_size: int | None = None,
    ) -> list[str]:
        """Generate captions for a sequence of PIL images with optional micro-batching."""
        if not images:
            return []

        rgb_images = [img.convert("RGB") for img in images]
        gen_kwargs = self._build_gen_kwargs(
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
        )
        step = batch_size if (batch_size is not None and batch_size > 0) else len(rgb_images)
        captions: list[str] = []

        for start in range(0, len(rgb_images), step):
            chunk = rgb_images[start : start + step]
            if self.is_blip:
                inputs = self.processor(images=chunk, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)
                output_ids = self.model.generate(pixel_values=pixel_values, **gen_kwargs)
                decoded = self.processor.batch_decode(output_ids, skip_special_tokens=True)
            else:
                inputs = self.image_processor(images=chunk, return_tensors="pt")
                pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)
                output_ids = self.model.generate(pixel_values=pixel_values, **gen_kwargs)
                decoded = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

            captions.extend(clean_caption(c) for c in decoded)

        return captions

    def caption_image(
        self,
        image: Image.Image,
        num_beams: int | None = None,
        max_new_tokens: int | None = None,
        repetition_penalty: float | None = None,
        length_penalty: float | None = None,
    ) -> str:
        """Generate a single caption for one PIL image."""
        return self.caption_batch(
            [image],
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
        )[0]

    def caption_regions(
        self,
        crops: Sequence[Image.Image],
        batched: bool | None = None,
        batch_size: int | None = None,
        num_beams: int | None = None,
        max_new_tokens: int | None = None,
        repetition_penalty: float | None = None,
    ) -> list[str]:
        """Caption region crops either sequentially (batch_size=1) or batched."""
        if not crops:
            return []
        use_batched = self.config.batched_regions if batched is None else batched
        effective_bs = (
            (self.config.region_batch_size if batch_size is None else batch_size)
            if use_batched
            else 1
        )
        return self.caption_batch(
            crops,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            batch_size=effective_bs,
        )
