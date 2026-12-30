"""Zero-shot CLIP label refinement to mitigate closed-set COCO detector misclassifications."""

from __future__ import annotations

from typing import Sequence

import torch
from PIL import Image

# Curated open-vocabulary scene labels combining common COCO objects + frequently
# missed real-world / Flickr8k objects (stroller, doll, crib, tree, house, etc.).
OPEN_SCENE_VOCAB: list[str] = [
    # People & toys / baby gear (often misclassified in COCO)
    "person", "child", "toddler", "baby", "boy", "girl", "man", "woman",
    "stroller", "doll", "toy", "stuffed animal", "baby crib", "high chair",
    "tricycle", "scooter", "wagon", "shopping cart", "wheelchair", "skateboard",
    "sled", "swing", "playground slide", "balloon", "kite", "frisbee", "ball",
    "soccer ball", "basketball", "baseball bat", "tennis racket", "surfboard",
    "skis", "snowboard",
    # Animals (COCO frequently confuses dark dogs with horses/sheep/bears)
    "dog", "puppy", "cat", "kitten", "horse", "pony", "cow", "sheep", "goat",
    "bear", "elephant", "zebra", "giraffe", "bird", "duck", "goose", "swan",
    "deer", "rabbit", "squirrel", "monkey", "lion", "tiger",
    # Vehicles & outdoor
    "bicycle", "motorcycle", "car", "van", "truck", "bus", "train", "airplane",
    "helicopter", "boat", "kayak", "canoe", "sailboat", "traffic light",
    "stop sign", "street sign", "fire hydrant", "parking meter", "bench",
    "lamp post", "fence", "gate", "bridge", "tent", "umbrella", "backpack",
    "handbag", "suitcase", "helmet", "hat", "sunglasses", "shoes", "boots",
    # Architecture & nature
    "house", "building", "porch", "stairs", "window", "door", "tree", "bush",
    "grass", "flower", "rock", "mountain", "cliff", "waterfall", "river",
    "lake", "beach", "snow", "statue", "fountain",
    # Indoor furniture & everyday objects
    "chair", "armchair", "couch", "sofa", "bed", "mattress", "crib", "table",
    "dining table", "desk", "bookshelf", "cabinet", "mirror", "clock", "lamp",
    "rug", "pillow", "blanket", "towel", "curtain", "bathtub", "toilet", "sink",
    "potted plant", "vase", "bottle", "cup", "mug", "bowl", "plate", "glass",
    "book", "laptop", "tv", "monitor", "cell phone", "camera", "guitar",
    "piano", "drum", "food", "pizza", "cake", "sandwich", "apple", "banana",
    "bucket", "basket", "box", "trash can", "ladder", "flag",
]

# Prompt templates averaged for zero-shot robustness (Radford et al., 2021)
_PROMPT_TEMPLATES = (
    "a photo of a {}",
    "a close-up photo of a {}",
)


class CLIPLabelRefiner:
    """Refines low/medium-confidence COCO detector labels using cached CLIP ViT-B/32."""

    def __init__(
        self,
        clip_evaluator: object,
        vocab: Sequence[str] | None = None,
    ) -> None:
        self.clip_eval = clip_evaluator
        self.vocab = list(vocab) if vocab is not None else list(OPEN_SCENE_VOCAB)
        self._label_to_idx = {lbl.lower(): i for i, lbl in enumerate(self.vocab)}
        self._text_features: torch.Tensor | None = None

    @torch.inference_mode()
    def _ensure_text_features(self) -> torch.Tensor:
        if self._text_features is not None:
            return self._text_features

        model = self.clip_eval.model
        processor = self.clip_eval.processor
        device = self.clip_eval.device

        # Compute normalized average embedding across prompt templates for every vocab label
        accum: torch.Tensor | None = None
        for template in _PROMPT_TEMPLATES:
            prompts = [template.format(lbl) for lbl in self.vocab]
            # Batch encode text cleanly
            feats_list = []
            for start in range(0, len(prompts), 64):
                inputs = processor(
                    text=prompts[start : start + 64],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=(device.type == "cuda"),
                ):
                    tf = model.get_text_features(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                    )
                tf = tf.float()
                tf = tf / tf.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                feats_list.append(tf)
            cat_tf = torch.cat(feats_list, dim=0)
            accum = cat_tf if accum is None else (accum + cat_tf)

        assert accum is not None
        avg = accum / float(len(_PROMPT_TEMPLATES))
        self._text_features = avg / avg.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return self._text_features

    @torch.inference_mode()
    def refine_detections(
        self,
        crops: Sequence[Image.Image],
        labels: Sequence[str],
        scores: Sequence[float],
        max_det_score: float = 0.92,
        min_margin: float = 0.032,
        min_clip_sim: float = 0.22,
    ) -> list[dict[str, object]]:
        """Check each cropped region against the open vocabulary via CLIP cosine similarity.

        Returns a list of dicts with ``label``, ``original_label``, ``refined``,
        ``clip_orig_sim``, and ``clip_best_sim``.
        """
        if not crops:
            return []

        text_feats = self._ensure_text_features()
        model = self.clip_eval.model
        processor = self.clip_eval.processor
        device = self.clip_eval.device

        # Encode all crops in one fast batch
        inputs = processor(
            images=[c.convert("RGB") for c in crops],
            return_tensors="pt",
        )
        pixel_values = inputs["pixel_values"].to(device)
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            img_feats = model.get_image_features(pixel_values=pixel_values)
        img_feats = img_feats.float()
        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        # Cosine similarity matrix: [num_crops, vocab_size]
        sims = img_feats @ text_feats.T

        results: list[dict[str, object]] = []
        for i, (orig_label, det_score) in enumerate(zip(labels, scores)):
            row = sims[i]
            best_idx = int(torch.argmax(row).item())
            best_label = self.vocab[best_idx]
            best_sim = float(row[best_idx].item())

            orig_key = orig_label.lower()
            if orig_key in self._label_to_idx:
                orig_sim = float(row[self._label_to_idx[orig_key]].item())
            else:
                # Encode unseen COCO label on the fly
                t_in = processor(
                    text=[f"a photo of a {orig_label}"],
                    return_tensors="pt",
                    padding=True,
                )
                t_in = {k: v.to(device) for k, v in t_in.items()}
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=(device.type == "cuda"),
                ):
                    of = model.get_text_features(**t_in)
                of = of.float()
                of = of / of.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                orig_sim = float((img_feats[i : i + 1] @ of.T).item())

            margin = best_sim - orig_sim
            # Never needlessly swap semantically identical parent/child labels like person -> boy/girl/child
            person_group = {"person", "child", "toddler", "baby", "boy", "girl", "man", "woman"}
            # Stricter threshold when detector is very confident (>= 0.90)
            req_margin = min_margin if det_score < 0.80 else (min_margin + 0.015)

            # Never overwrite a valid non-person object (e.g., crib behind a child)
            # with a person-group label, since Faster R-CNN already excels at people.
            should_relabel = (
                det_score <= max_det_score
                and best_label.lower() != orig_key
                and not (orig_key in person_group and best_label.lower() in person_group and det_score >= 0.92)
                and not (orig_key not in person_group and best_label.lower() in person_group)
                and best_sim >= min_clip_sim
                and margin >= req_margin
            )
            results.append(
                {
                    "label": best_label if should_relabel else orig_label,
                    "original_label": orig_label,
                    "refined": bool(should_relabel),
                    "clip_orig_sim": round(orig_sim, 4),
                    "clip_best_sim": round(best_sim, 4),
                }
            )
        return results
