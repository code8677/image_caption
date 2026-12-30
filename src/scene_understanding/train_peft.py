"""Parameter-efficient fine-tuning for ViT-GPT2: separate LoRA and QLoRA (4-bit NF4) pipelines.

Designed for strict apples-to-apples comparison against full fine-tuning (train.py):
  - Same base model: nlpconnect/vit-gpt2-image-captioning
  - Same Flickr8k splits: 6,000 train / 1,000 val / 1,000 held-out test
  - Same single-shift teacher-forcing cross-entropy loss (no GPT-2 double-shift)
  - Same validation CIDEr-D checkpoint selection (n=250 val subset)
  - Same random seed (42) and optimizer family (AdamW + cosine LR schedule)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Literal

import bitsandbytes as bnb
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    VisionEncoderDecoderModel,
    get_cosine_schedule_with_warmup,
)
from transformers.pytorch_utils import Conv1D

from scene_understanding.config import PipelineConfig
from scene_understanding.data import Flickr8kCaptionTrainDataset, load_flickr8k_split
from scene_understanding.train import (
    _compute_shifted_lm_loss,
    _evaluate_val_generation,
    _evaluate_val_loss,
)
from scene_understanding.utils import get_peak_memory_mb, reset_peak_memory, resolve_device, set_seed

PeftMethod = Literal["lora", "qlora"]

# Target projections across BOTH the ViT encoder (query/key/value/dense)
# and the GPT-2 self- & cross-attention decoder (c_attn/q_attn/c_proj).
VIT_GPT2_LORA_TARGETS: list[str] = ["query", "key", "value", "c_attn", "q_attn", "c_proj"]


def _dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024**2), 2)


def _convert_conv1d_and_linear_to_4bit(
    root: nn.Module,
    skip_names: tuple[str, ...] = ("lm_head",),
    compute_dtype: torch.dtype = torch.float16,
) -> tuple[int, int]:
    """Recursively replace nn.Linear and HuggingFace Conv1D modules with 4-bit NF4 Linear4bit.

    Conv1D stores weights transposed as (in_features, out_features), whereas
    Linear4bit/Linear expects (out_features, in_features). This handles both cleanly
    with NF4 quantization + double quantization (compress_statistics=True).
    """
    converted_linear = 0
    converted_conv1d = 0

    for name, child in list(root.named_children()):
        if name in skip_names:
            continue

        if isinstance(child, Conv1D):
            in_features = child.weight.shape[0]
            out_features = child.weight.shape[1]
            has_bias = child.bias is not None
            q_layer = bnb.nn.Linear4bit(
                in_features,
                out_features,
                bias=has_bias,
                compute_dtype=compute_dtype,
                compress_statistics=True,
                quant_type="nf4",
            )
            # Transpose Conv1D (in, out) -> Linear (out, in)
            weight_data = child.weight.data.t().contiguous().to(torch.float16)
            q_layer.weight = bnb.nn.Params4bit(
                weight_data,
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
            )
            if has_bias:
                q_layer.bias = nn.Parameter(
                    child.bias.data.clone().to(compute_dtype), requires_grad=False
                )
            setattr(root, name, q_layer)
            converted_conv1d += 1
        elif isinstance(child, nn.Linear):
            has_bias = child.bias is not None
            q_layer = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=has_bias,
                compute_dtype=compute_dtype,
                compress_statistics=True,
                quant_type="nf4",
            )
            weight_data = child.weight.data.contiguous().to(torch.float16)
            q_layer.weight = bnb.nn.Params4bit(
                weight_data,
                requires_grad=False,
                compress_statistics=True,
                quant_type="nf4",
            )
            if has_bias:
                q_layer.bias = nn.Parameter(
                    child.bias.data.clone().to(compute_dtype), requires_grad=False
                )
            setattr(root, name, q_layer)
            converted_linear += 1
        else:
            c_lin, c_conv = _convert_conv1d_and_linear_to_4bit(
                child, skip_names=skip_names, compute_dtype=compute_dtype
            )
            converted_linear += c_lin
            converted_conv1d += c_conv

    return converted_linear, converted_conv1d


def _replace_conv1d_with_linear(root: nn.Module) -> int:
    """Replace GPT-2 Conv1D layers with equivalent nn.Linear layers (for clean PEFT merge)."""
    count = 0
    for name, child in list(root.named_children()):
        if isinstance(child, Conv1D):
            in_features, out_features = child.weight.shape
            lin = nn.Linear(in_features, out_features, bias=(child.bias is not None))
            lin.weight.data.copy_(child.weight.data.t().contiguous())
            if child.bias is not None:
                lin.bias.data.copy_(child.bias.data)
            setattr(root, name, lin)
            count += 1
        else:
            count += _replace_conv1d_with_linear(child)
    return count


def _replace_linear_with_conv1d(root: nn.Module, target_names: set[str]) -> int:
    """Convert merged nn.Linear layers back to GPT-2 Conv1D format so HF from_pretrained loads natively."""
    count = 0
    for name, child in list(root.named_children()):
        if name in target_names and isinstance(child, nn.Linear):
            out_features, in_features = child.weight.shape
            c1d = Conv1D(out_features, in_features)
            c1d.weight.data.copy_(child.weight.data.t().contiguous())
            if child.bias is not None:
                c1d.bias.data.copy_(child.bias.data)
            setattr(root, name, c1d)
            count += 1
        else:
            count += _replace_linear_with_conv1d(child, target_names)
    return count


def _count_params(model: nn.Module) -> dict[str, Any]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": round(pct, 4),
    }


def _merge_adapter_into_standalone_checkpoint(
    base_model_id: str,
    adapter_dir: Path,
    merged_output_dir: Path,
    image_processor: Any,
    tokenizer: Any,
    conv1d_converted_to_linear: bool = False,
) -> None:
    """Merge a saved LoRA/QLoRA adapter onto a clean FP32 base model and export standalone weights."""
    base = VisionEncoderDecoderModel.from_pretrained(base_model_id)
    base.config.pad_token_id = tokenizer.pad_token_id
    if base.config.decoder_start_token_id is None:
        base.config.decoder_start_token_id = (
            tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
        )
    conv1d_names: set[str] = set()
    if conv1d_converted_to_linear:
        # Track every Conv1D module name inside decoder so we restore exact GPT-2 layout after merge
        for mod_name, mod in base.decoder.named_modules():
            if isinstance(mod, Conv1D):
                conv1d_names.add(mod_name.split(".")[-1])
        _replace_conv1d_with_linear(base.decoder)
    peft_loaded = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_loaded.merge_and_unload()
    if conv1d_names:
        _replace_linear_with_conv1d(merged.decoder, conv1d_names)
    merged_output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_output_dir)
    image_processor.save_pretrained(merged_output_dir)
    tokenizer.save_pretrained(merged_output_dir)
    del merged, peft_loaded, base


def train_vit_gpt2_peft(
    config: PipelineConfig,
    method: PeftMethod = "lora",
    base_model: str | None = None,
    output_dir: str | Path | None = None,
    epochs: int = 3,
    batch_size: int = 24,
    grad_accum_steps: int = 2,
    learning_rate: float = 2e-4,
    captions_per_image: int = 3,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    save_history_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train ViT-GPT2 with either LoRA (FP16) or QLoRA (4-bit NF4 double-quantized).

    Saves:
      1. Lightweight PEFT adapter weights under ``<output_dir>/adapter``
      2. Merged standalone HF checkpoint under ``<output_dir>`` for direct inference/eval
      3. Full training history & VRAM/parameter stats JSON
    """
    if method not in ("lora", "qlora"):
        raise ValueError(f"method must be 'lora' or 'qlora', got {method}")

    set_seed(config.seed)
    device = resolve_device(config.device)
    if method == "qlora" and device.type != "cuda":
        raise RuntimeError("QLoRA (4-bit NF4 bitsandbytes) requires a CUDA GPU.")

    ecfg = config.evaluation
    model_id = base_model or config.captioner.model_name
    out_dir = Path(output_dir or f"checkpoints/vit-gpt2-flickr8k-{method}")
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    hist_path = Path(save_history_path or f"results/metrics/training_history_{method}.json")
    hist_path.parent.mkdir(parents=True, exist_ok=True)

    use_amp = device.type == "cuda"
    tag = method.upper()

    print(f"[{tag}] Loading Flickr8k train & validation splits from {ecfg.dataset_name} ...")
    train_samples = load_flickr8k_split("train", ecfg.dataset_name, ecfg.data_dir)
    val_samples = load_flickr8k_split("validation", ecfg.dataset_name, ecfg.data_dir)
    print(f"[{tag}] Train images: {len(train_samples)} | Val images: {len(val_samples)}")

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

    quant_stats: dict[str, int] = {"quantized_linear": 0, "quantized_conv1d": 0}
    orig_param_count = sum(p.numel() for p in model.parameters())

    if method == "qlora":
        # Freeze all base weights and quantize Linear + GPT-2 Conv1D to 4-bit NF4 (double quant)
        for p in model.parameters():
            p.requires_grad = False
        c_lin, c_conv = _convert_conv1d_and_linear_to_4bit(
            model, skip_names=("lm_head",), compute_dtype=torch.float16
        )
        quant_stats = {"quantized_linear": c_lin, "quantized_conv1d": c_conv}
        print(f"[QLoRA] Quantized {c_lin} Linear + {c_conv} GPT-2 Conv1D layers to 4-bit NF4 (double quant).")
        # Move entire model (including Params4bit) onto CUDA so bnb packs weights cleanly.
        # Cast all remaining non-quantized floating parameters/buffers (embeddings, Conv2d, LayerNorm, lm_head) to fp16.
        model.to(device)
        for p in model.parameters():
            if not isinstance(p, bnb.nn.Params4bit) and p.is_floating_point():
                p.data = p.data.to(torch.float16)
        for b in model.buffers():
            if b.is_floating_point():
                b.data = b.data.to(torch.float16)
    else:
        # Standard LoRA: keep frozen base model on GPU in FP16 for fair VRAM efficiency
        for p in model.parameters():
            p.requires_grad = False
        model.to(device=device, dtype=torch.float16)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=VIT_GPT2_LORA_TARGETS,
    )
    model = get_peft_model(model, lora_cfg)
    # Keep trainable LoRA matrices in FP32 for stable AMP GradScaler optimization
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    param_stats = _count_params(model)
    # Report trainable percentage relative to the ORIGINAL FP32 model parameter count
    param_stats["original_base_params"] = int(orig_param_count)
    param_stats["trainable_pct_of_base"] = round(
        100.0 * param_stats["trainable_params"] / max(1, orig_param_count), 4
    )
    print(
        f"[{tag}] Trainable params: {param_stats['trainable_params']:,} / "
        f"{orig_param_count:,} ({param_stats['trainable_pct_of_base']:.3f}%)"
    )

    train_ds = Flickr8kCaptionTrainDataset(
        train_samples,
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_label_length=config.training.max_label_length,
        captions_per_image=captions_per_image,
    )
    val_ds = Flickr8kCaptionTrainDataset(
        val_samples,
        image_processor=image_processor,
        tokenizer=tokenizer,
        max_label_length=config.training.max_label_length,
        captions_per_image=1,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_opt_steps = max(1, math.ceil(len(train_loader) / grad_accum_steps) * epochs)
    warmup_steps = int(total_opt_steps * 0.1)

    optimizer = (
        bnb.optim.PagedAdamW8bit(trainable_params, lr=learning_rate, weight_decay=0.01)
        if method == "qlora"
        else AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    reset_peak_memory(device)
    history: list[dict[str, Any]] = []
    best_cider = -1.0
    best_epoch = 0
    train_start = time.perf_counter()

    # Epoch 0 baseline validation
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
        f"[{tag} Epoch 0 Baseline] val_loss={val_loss_0:.4f} | "
        f"BLEU-4={val_metrics_0['BLEU-4']:.4f} | CIDEr={val_metrics_0['CIDEr']:.4f}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        steps_in_epoch = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"{tag} Epoch {epoch}/{epochs}")
        for step, batch in enumerate(pbar, start=1):
            raw_loss = _compute_shifted_lm_loss(model, batch, device, use_amp)
            loss = raw_loss / grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += float(raw_loss.item())
            steps_in_epoch += 1

            if step % grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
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

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_metrics": val_metrics,
                "elapsed_sec": round(elapsed, 1),
            }
        )
        print(
            f"[{tag} Epoch {epoch}/{epochs}] train_loss={avg_train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | BLEU-4={val_metrics['BLEU-4']:.4f} | "
            f"CIDEr={val_metrics['CIDEr']:.4f} | elapsed={elapsed:.1f}s"
        )

        if val_metrics["CIDEr"] > best_cider:
            best_cider = val_metrics["CIDEr"]
            best_epoch = epoch
            model.save_pretrained(adapter_dir)
            print(f"  -> Saved best {tag} adapter to {adapter_dir} (CIDEr={best_cider:.4f})")

    peak_train_vram_mb = round(get_peak_memory_mb(device), 1)
    adapter_size_mb = _dir_size_mb(adapter_dir)
    total_elapsed = round(time.perf_counter() - train_start, 1)

    # Free GPU before merging adapter on CPU into standalone Hugging Face checkpoint
    del model, optimizer, scheduler, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[{tag}] Merging best Epoch {best_epoch} adapter into standalone checkpoint {out_dir} ...")
    _merge_adapter_into_standalone_checkpoint(
        base_model_id=model_id,
        adapter_dir=adapter_dir,
        merged_output_dir=out_dir,
        image_processor=image_processor,
        tokenizer=tokenizer,
        conv1d_converted_to_linear=(method == "qlora"),
    )

    summary = {
        "method": method,
        "base_model": model_id,
        "output_dir": str(out_dir),
        "adapter_dir": str(adapter_dir),
        "adapter_size_mb": adapter_size_mb,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": VIT_GPT2_LORA_TARGETS,
        "optimizer": "PagedAdamW8bit" if method == "qlora" else "AdamW",
        "quantization": "4-bit NF4 (double quant)" if method == "qlora" else "None (FP16 frozen base)",
        **quant_stats,
        **param_stats,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "learning_rate": learning_rate,
        "captions_per_image": captions_per_image,
        "train_pairs": len(train_ds),
        "best_epoch": best_epoch,
        "best_val_cider": best_cider,
        "peak_train_vram_mb": peak_train_vram_mb,
        "total_elapsed_sec": total_elapsed,
        "history": history,
    }
    with hist_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[{tag}] Complete! Adapter={adapter_size_mb} MiB | "
        f"Peak VRAM={peak_train_vram_mb} MiB | Time={total_elapsed}s | History={hist_path}"
    )
    return summary
