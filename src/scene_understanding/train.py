"""Fine-tuning pipeline for ViT-GPT2 on the Flickr8k training split."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    VisionEncoderDecoderModel,
    get_cosine_schedule_with_warmup,
)

from scene_understanding.captioner import clean_caption
from scene_understanding.config import PipelineConfig
from scene_understanding.data import Flickr8kCaptionTrainDataset, load_flickr8k_split
from scene_understanding.metrics import compute_all_text_metrics
from scene_understanding.utils import resolve_device, set_seed


def _compute_shifted_lm_loss(
    model: VisionEncoderDecoderModel,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    use_amp: bool,
) -> torch.Tensor:
    """Compute exact single-shift cross-entropy loss avoiding GPT-2 double-shifting."""
    pixel_values = batch["pixel_values"].to(device, non_blocking=True)
    decoder_input_ids = batch["decoder_input_ids"].to(device, non_blocking=True)
    decoder_attention_mask = batch["decoder_attention_mask"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        outputs = model(
            pixel_values=pixel_values,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
        )
        logits = outputs.logits
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            labels.reshape(-1),
            ignore_index=-100,
        )
    return loss


def _evaluate_val_loss(
    model: VisionEncoderDecoderModel,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    with torch.inference_mode():
        for batch in val_loader:
            loss = _compute_shifted_lm_loss(model, batch, device, use_amp)
            total_loss += float(loss.item())
            total_batches += 1
    return total_loss / max(1, total_batches)


@torch.inference_mode()
def _evaluate_val_generation(
    model: VisionEncoderDecoderModel,
    image_processor: Any,
    tokenizer: Any,
    val_samples: list[Any],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 16,
    max_samples: int = 250,
    num_beams: int = 3,
    max_new_tokens: int = 32,
) -> dict[str, float]:
    model.eval()
    subset = val_samples[:max_samples]
    preds: list[str] = []
    refs: list[list[str]] = [s.captions for s in subset]
    gen_kwargs: dict[str, object] = {
        "max_new_tokens": max_new_tokens,
        "num_beams": num_beams,
        "do_sample": False,
    }
    if num_beams > 1:
        gen_kwargs["early_stopping"] = True

    for start in range(0, len(subset), batch_size):
        chunk = [s.image for s in subset[start : start + batch_size]]
        inputs = image_processor(images=chunk, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out_ids = model.generate(pixel_values=pixel_values, **gen_kwargs)
        preds.extend(clean_caption(c) for c in tokenizer.batch_decode(out_ids, skip_special_tokens=True))

    return compute_all_text_metrics(preds, refs)


def train_vit_gpt2(
    config: PipelineConfig,
    base_model: str | None = None,
    epochs: int | None = None,
    captions_per_image: int | None = None,
    save_history_path: str | Path = "results/metrics/training_history.json",
) -> dict[str, Any]:
    """Fine-tune ViT-GPT2 strictly on Flickr8k train split, selecting best checkpoint on val."""
    set_seed(config.seed)
    device = resolve_device(config.device)
    tcfg = config.training
    ecfg = config.evaluation

    model_id = base_model or config.captioner.model_name
    num_epochs = tcfg.epochs if epochs is None else epochs
    caps_per_img = tcfg.captions_per_image if captions_per_image is None else captions_per_image
    use_amp = bool(tcfg.use_amp and device.type == "cuda")

    output_dir = Path(tcfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Train] Loading Flickr8k train & validation splits from {ecfg.dataset_name} ...")
    train_samples = load_flickr8k_split("train", ecfg.dataset_name, ecfg.data_dir)
    val_samples = load_flickr8k_split("validation", ecfg.dataset_name, ecfg.data_dir)
    print(f"[Train] Train images: {len(train_samples)} | Val images: {len(val_samples)}")

    image_processor = AutoImageProcessor.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    model.config.pad_token_id = tokenizer.pad_token_id
    if model.config.decoder_start_token_id is None:
        model.config.decoder_start_token_id = (
            tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
        )
    model.to(device)

    train_ds = Flickr8kCaptionTrainDataset(
        train_samples,
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_label_length=tcfg.max_label_length,
        captions_per_image=caps_per_img,
    )
    val_ds = Flickr8kCaptionTrainDataset(
        val_samples,
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_label_length=tcfg.max_label_length,
        captions_per_image=1,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg.batch_size,
        shuffle=True,
        num_workers=tcfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tcfg.batch_size,
        shuffle=False,
        num_workers=tcfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    total_opt_steps = max(1, math.ceil(len(train_loader) / tcfg.grad_accum_steps) * num_epochs)
    warmup_steps = int(total_opt_steps * tcfg.warmup_ratio)

    optimizer = AdamW(model.parameters(), lr=tcfg.learning_rate, weight_decay=tcfg.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, Any]] = []
    best_cider = -1.0
    best_epoch = 0
    train_start = time.perf_counter()

    # Record epoch 0 baseline validation metrics
    val_loss_0 = _evaluate_val_loss(model, val_loader, device, use_amp)
    val_metrics_0 = _evaluate_val_generation(
        model, image_processor, tokenizer, val_samples, device, use_amp, max_samples=250
    )
    history.append(
        {
            "epoch": 0,
            "train_loss": None,
            "val_loss": round(val_loss_0, 4),
            "val_metrics": val_metrics_0,
            "elapsed_sec": 0.0,
        }
    )
    print(
        f"[Epoch 0 Baseline] val_loss={val_loss_0:.4f} | "
        f"BLEU-4={val_metrics_0['BLEU-4']:.4f} | CIDEr={val_metrics_0['CIDEr']:.4f}"
    )

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        steps_in_epoch = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}")
        for step, batch in enumerate(pbar, start=1):
            raw_loss = _compute_shifted_lm_loss(model, batch, device, use_amp)
            loss = raw_loss / tcfg.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += float(raw_loss.item())
            steps_in_epoch += 1

            if step % tcfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()

            pbar.set_postfix(
                loss=f"{running_loss / steps_in_epoch:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        avg_train_loss = running_loss / max(1, steps_in_epoch)
        val_loss = _evaluate_val_loss(model, val_loader, device, use_amp)
        val_metrics = _evaluate_val_generation(
            model, image_processor, tokenizer, val_samples, device, use_amp, max_samples=250
        )
        elapsed = time.perf_counter() - train_start

        epoch_rec = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_metrics": val_metrics,
            "elapsed_sec": round(elapsed, 1),
        }
        history.append(epoch_rec)
        print(
            f"[Epoch {epoch}/{num_epochs}] train_loss={avg_train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | BLEU-4={val_metrics['BLEU-4']:.4f} | "
            f"CIDEr={val_metrics['CIDEr']:.4f} | elapsed={elapsed:.1f}s"
        )

        if val_metrics["CIDEr"] > best_cider:
            best_cider = val_metrics["CIDEr"]
            best_epoch = epoch
            model.save_pretrained(output_dir)
            image_processor.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"  -> Saved new best checkpoint to {output_dir} (CIDEr={best_cider:.4f})")

    summary = {
        "base_model": model_id,
        "output_dir": str(output_dir),
        "epochs": num_epochs,
        "batch_size": tcfg.batch_size,
        "grad_accum_steps": tcfg.grad_accum_steps,
        "learning_rate": tcfg.learning_rate,
        "captions_per_image": caps_per_img,
        "train_pairs": len(train_ds),
        "best_epoch": best_epoch,
        "best_val_cider": best_cider,
        "total_elapsed_sec": round(time.perf_counter() - train_start, 1),
        "history": history,
    }

    hist_path = Path(save_history_path)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with hist_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Train] History saved to {hist_path}")
    return summary
