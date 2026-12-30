"""Flickr8k dataset loader, splitter verification, and PyTorch training dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict, load_dataset
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class Flickr8kSample:
    """Single Flickr8k image with its 5 reference captions."""

    image_id: str
    image: Image.Image
    captions: list[str]


def _extract_captions(row: dict[str, Any]) -> list[str]:
    """Extract caption list robustly across different Hugging Face Flickr8k mirrors."""
    captions: list[str] = []
    if "captions" in row and isinstance(row["captions"], list):
        captions = [str(c).strip() for c in row["captions"] if str(c).strip()]
    else:
        for i in range(5):
            key = f"caption_{i}"
            if key in row and row[key]:
                captions.append(str(row[key]).strip())
        if not captions and "caption" in row and row["caption"]:
            val = row["caption"]
            if isinstance(val, list):
                captions = [str(c).strip() for c in val if str(c).strip()]
            else:
                captions = [str(val).strip()]
    return captions


def download_flickr8k(
    dataset_name: str = "jxie/flickr8k",
    cache_dir: str | Path | None = None,
) -> DatasetDict:
    """Download and cache the standardized Flickr8k dataset from Hugging Face."""
    kwargs: dict[str, Any] = {}
    if cache_dir is not None:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        kwargs["cache_dir"] = str(cache_path)
    ds = load_dataset(dataset_name, **kwargs)
    return ds


def load_flickr8k_split(
    split: str = "test",
    dataset_name: str = "jxie/flickr8k",
    cache_dir: str | Path | None = None,
    max_samples: int | None = None,
) -> list[Flickr8kSample]:
    """Load one standardized split ('train', 'validation', or 'test') of Flickr8k.

    Each item contains the RGB PIL image and all 5 human reference captions.
    """
    ds_dict = download_flickr8k(dataset_name=dataset_name, cache_dir=cache_dir)
    if split not in ds_dict:
        # Handle mirrors naming 'dev' instead of 'validation'
        if split == "validation" and "dev" in ds_dict:
            split = "dev"
        else:
            raise KeyError(f"Split '{split}' not in dataset splits: {list(ds_dict.keys())}")

    ds = ds_dict[split]
    limit = len(ds) if (max_samples is None or max_samples <= 0) else min(len(ds), max_samples)

    samples: list[Flickr8kSample] = []
    for idx in range(limit):
        row = ds[idx]
        img = row["image"]
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        img = img.convert("RGB")
        captions = _extract_captions(row)
        image_id = str(row.get("image_id", row.get("filename", f"{split}_{idx:04d}")))
        samples.append(Flickr8kSample(image_id=image_id, image=img, captions=captions))
    return samples


def verify_split_disjointness(
    train_samples: list[Flickr8kSample],
    val_samples: list[Flickr8kSample],
    test_samples: list[Flickr8kSample],
) -> dict[str, Any]:
    """Verify strict separation between train/validation/test image IDs (if provided)."""
    train_ids = {s.image_id for s in train_samples}
    val_ids = {s.image_id for s in val_samples}
    test_ids = {s.image_id for s in test_samples}
    return {
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "test_count": len(test_samples),
        "train_val_overlap": len(train_ids & val_ids),
        "train_test_overlap": len(train_ids & test_ids),
        "val_test_overlap": len(val_ids & test_ids),
    }


def save_dataset_manifest(
    info: dict[str, Any],
    output_path: str | Path = "results/metrics/dataset_manifest.json",
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return out


class Flickr8kCaptionTrainDataset(Dataset):
    """PyTorch Dataset flattening (image, caption) pairs for encoder-decoder fine-tuning.

    Pre-processes unique images once into float16 tensors in host RAM so Windows
    single-process DataLoaders run near GPU saturation speed.
    """

    def __init__(
        self,
        samples: list[Flickr8kSample],
        image_processor: Any,
        tokenizer: Any,
        max_label_length: int = 36,
        captions_per_image: int = 5,
        cache_pixels: bool = True,
    ) -> None:
        self.samples = samples
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.max_label_length = max_label_length
        self.cache_pixels = cache_pixels
        self._pixel_cache: list[torch.Tensor] | None = None

        if cache_pixels and len(samples) > 0:
            self._pixel_cache = []
            chunk = 64
            for start in range(0, len(samples), chunk):
                imgs = [s.image for s in samples[start : start + chunk]]
                pv = image_processor(images=imgs, return_tensors="pt")["pixel_values"].to(torch.float16)
                for i in range(pv.size(0)):
                    self._pixel_cache.append(pv[i].contiguous())

        self.eos_token_id = (
            self.tokenizer.eos_token_id
            if self.tokenizer.eos_token_id is not None
            else self.tokenizer.pad_token_id
        )
        self.pad_token_id = self.tokenizer.pad_token_id

        self.pairs: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for img_idx, sample in enumerate(samples):
            for cap in sample.captions[:captions_per_image]:
                # Exact single-shift teacher forcing for GPT-2 decoder:
                # decoder_input_ids: [BOS, w_0, ..., w_{T-1}, PAD, ...]
                # labels:            [w_0, ..., w_{T-1}, EOS, -100, ...]
                raw_ids = self.tokenizer.encode(
                    cap.strip(),
                    add_special_tokens=False,
                    truncation=True,
                    max_length=self.max_label_length - 1,
                )
                dec_in = [self.eos_token_id] + raw_ids
                tgt = raw_ids + [self.eos_token_id]
                attn = [1] * len(dec_in)

                pad_len = self.max_label_length - len(dec_in)
                if pad_len > 0:
                    dec_in.extend([self.pad_token_id] * pad_len)
                    tgt.extend([-100] * pad_len)
                    attn.extend([0] * pad_len)

                self.pairs.append(
                    (
                        img_idx,
                        torch.tensor(dec_in, dtype=torch.long),
                        torch.tensor(attn, dtype=torch.long),
                        torch.tensor(tgt, dtype=torch.long),
                    )
                )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        img_idx, dec_in, attn, labels = self.pairs[index]
        if self._pixel_cache is not None:
            pixel_values = self._pixel_cache[img_idx].float()
        else:
            image = self.samples[img_idx].image
            pixel_values = self.image_processor(images=image, return_tensors="pt")[
                "pixel_values"
            ].squeeze(0)
        return {
            "pixel_values": pixel_values,
            "decoder_input_ids": dec_in,
            "decoder_attention_mask": attn,
            "labels": labels,
        }
