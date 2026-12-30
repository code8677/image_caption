"""Rigorous Flickr8k evaluation and inference optimization benchmarking suite."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from scene_understanding.captioner import VisionCaptioner
from scene_understanding.config import CaptionConfig, DetectorConfig, PipelineConfig
from scene_understanding.data import Flickr8kSample, load_flickr8k_split
from scene_understanding.detector import RegionDetector, crop_region
from scene_understanding.metrics import CLIPScoreEvaluator, compute_all_text_metrics
from scene_understanding.utils import (
    cuda_timer,
    get_device_info,
    get_peak_memory_mb,
    reset_peak_memory,
    resolve_device,
    set_seed,
)


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_captioner_on_split(
    model_name: str,
    samples: list[Flickr8kSample],
    precision: str = "fp16",
    num_beams: int = 3,
    repetition_penalty: float = 1.2,
    max_new_tokens: int = 32,
    batch_size: int = 16,
    device: str = "auto",
    clip_evaluator: CLIPScoreEvaluator | None = None,
    clip_batch_size: int = 64,
    label: str | None = None,
    save_predictions_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a captioning model on a Flickr8k split and return metrics + latency/VRAM."""
    resolved_dev = resolve_device(device)
    cap_cfg = CaptionConfig(
        model_name=model_name,
        precision="fp16" if precision == "fp16" else "fp32",
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        repetition_penalty=repetition_penalty,
    )
    captioner = VisionCaptioner(cap_cfg, device=str(resolved_dev))

    images = [s.image for s in samples]
    references = [s.captions for s in samples]

    # Warm-up pass to exclude CUDA kernel compilation from timing
    if images:
        _ = captioner.caption_batch(images[: min(2, len(images))], batch_size=min(2, len(images)))

    reset_peak_memory(resolved_dev)
    predictions: list[str] = []
    start = time.perf_counter()
    if resolved_dev.type == "cuda":
        torch.cuda.synchronize(resolved_dev)

    for idx in tqdm(
        range(0, len(images), batch_size),
        desc=f"Eval {label or model_name} ({precision}, B={num_beams})",
    ):
        chunk = images[idx : idx + batch_size]
        predictions.extend(captioner.caption_batch(chunk, batch_size=batch_size))

    if resolved_dev.type == "cuda":
        torch.cuda.synchronize(resolved_dev)
    elapsed_sec = time.perf_counter() - start
    peak_vram_mb = get_peak_memory_mb(resolved_dev)

    text_metrics = compute_all_text_metrics(predictions, references)

    clip_score = None
    clip_cosine = None
    per_sample_clip: list[float] = []
    if clip_evaluator is not None:
        # Release captioner before CLIP forward if desired? Wait, 8GB VRAM easily holds both or we can score after deleting captioner!
        del captioner
        _clear_cuda()
        clip_out = clip_evaluator.score_pairs(
            images, predictions, batch_size=clip_batch_size, show_progress=True
        )
        clip_score = clip_out["CLIPScore"]
        clip_cosine = clip_out["CLIP_Cosine"]
        per_sample_clip = clip_out["per_sample"]
    else:
        del captioner
        _clear_cuda()

    n = max(1, len(samples))
    result: dict[str, Any] = {
        "label": label or f"{Path(model_name).name}_{precision}_b{num_beams}",
        "model_name": model_name,
        "precision": precision,
        "num_beams": num_beams,
        "repetition_penalty": repetition_penalty,
        "batch_size": batch_size,
        "num_samples": len(samples),
        **text_metrics,
        "CLIPScore": clip_score,
        "CLIP_Cosine": clip_cosine,
        "total_time_sec": round(elapsed_sec, 2),
        "latency_ms_per_img": round((elapsed_sec * 1000.0) / n, 2),
        "throughput_img_per_sec": round(n / max(elapsed_sec, 1e-9), 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }

    if save_predictions_path is not None:
        out_p = Path(save_predictions_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, (s, pred) in enumerate(zip(samples, predictions)):
            rec: dict[str, Any] = {
                "image_id": s.image_id,
                "prediction": pred,
                "references": s.captions,
            }
            if per_sample_clip:
                rec["clip_score"] = per_sample_clip[i]
            rows.append(rec)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump({"summary": result, "predictions": rows}, f, indent=2)

    return result


def benchmark_region_inference(
    model_name: str,
    samples: list[Flickr8kSample],
    detector_cfg: DetectorConfig | None = None,
    device: str = "auto",
    num_images: int = 50,
    num_beams: int = 3,
    max_new_tokens: int = 24,
) -> list[dict[str, Any]]:
    """Compare FP32/FP16 × Sequential/Batched dense region captioning latency and VRAM."""
    resolved_dev = resolve_device(device)
    det_cfg = detector_cfg or DetectorConfig()
    subset = samples[: min(num_images, len(samples))]

    # Pre-detect regions once so comparison isolates caption decoding mode fairly
    detector = RegionDetector(det_cfg, device=str(resolved_dev))
    all_crops: list[list[Image.Image]] = []
    det_times_ms: list[float] = []
    for s in tqdm(subset, desc="Detecting regions for benchmark"):
        with cuda_timer(resolved_dev) as t_det:
            dets = detector.detect(s.image)
            crops = detector.crop_detections(s.image, dets)
        det_times_ms.append(t_det["ms"])
        all_crops.append(crops)

    mean_det_ms = float(np.mean(det_times_ms)) if det_times_ms else 0.0
    total_regions = sum(len(c) for c in all_crops)
    mean_regions = total_regions / max(1, len(subset))
    del detector
    _clear_cuda()

    configs = [
        ("fp32", False, 1),
        ("fp32", True, 8),
        ("fp16", False, 1),
        ("fp16", True, 8),
    ]
    rows: list[dict[str, Any]] = []
    for precision, batched, reg_bs in configs:
        if resolved_dev.type != "cuda" and precision == "fp16":
            continue
        cap_cfg = CaptionConfig(
            model_name=model_name,
            precision=precision,  # type: ignore[arg-type]
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            batched_regions=batched,
            region_batch_size=reg_bs,
        )
        captioner = VisionCaptioner(cap_cfg, device=str(resolved_dev))
        # Warm-up
        if subset:
            _ = captioner.caption_image(subset[0].image)
            if all_crops[0]:
                _ = captioner.caption_regions(all_crops[0], batched=batched, batch_size=reg_bs)

        reset_peak_memory(resolved_dev)
        global_ms_list: list[float] = []
        region_ms_list: list[float] = []

        for s, crops in tqdm(
            zip(subset, all_crops),
            total=len(subset),
            desc=f"Region Bench ({precision}, batched={batched})",
        ):
            with cuda_timer(resolved_dev) as t_g:
                _ = captioner.caption_image(s.image)
            global_ms_list.append(t_g["ms"])

            with cuda_timer(resolved_dev) as t_r:
                if crops:
                    _ = captioner.caption_regions(crops, batched=batched, batch_size=reg_bs)
            region_ms_list.append(t_r["ms"])

        peak_vram = get_peak_memory_mb(resolved_dev)
        mean_g = float(np.mean(global_ms_list))
        mean_r = float(np.mean(region_ms_list))
        mean_total = mean_g + mean_det_ms + mean_r

        rows.append(
            {
                "mode": f"{precision.upper()} {'Batched' if batched else 'Sequential'}",
                "precision": precision,
                "batched_regions": batched,
                "region_batch_size": reg_bs,
                "num_beams": num_beams,
                "num_images": len(subset),
                "total_regions": total_regions,
                "avg_regions_per_img": round(mean_regions, 2),
                "global_ms": round(mean_g, 2),
                "detect_ms": round(mean_det_ms, 2),
                "region_ms": round(mean_r, 2),
                "total_ms_per_img": round(mean_total, 2),
                "ms_per_region": round(
                    sum(region_ms_list) / max(1, total_regions), 2
                ),
                "peak_vram_mb": round(peak_vram, 1),
            }
        )
        del captioner
        _clear_cuda()

    # Compute speedup relative to slowest baseline (FP32 Sequential)
    if rows:
        base_reg = rows[0]["region_ms"]
        base_tot = rows[0]["total_ms_per_img"]
        for r in rows:
            r["region_speedup"] = round(base_reg / max(r["region_ms"], 1e-6), 2)
            r["total_speedup"] = round(base_tot / max(r["total_ms_per_img"], 1e-6), 2)
    return rows


def benchmark_padding_ablation(
    model_name: str,
    samples: list[Flickr8kSample],
    deltas: tuple[float, ...] = (0.0, 0.10, 0.15, 0.25),
    detector_cfg: DetectorConfig | None = None,
    clip_evaluator: CLIPScoreEvaluator | None = None,
    device: str = "auto",
    num_images: int = 100,
) -> list[dict[str, Any]]:
    """Measure how spatial padding delta affects region caption CLIPScore alignment."""
    resolved_dev = resolve_device(device)
    det_cfg = detector_cfg or DetectorConfig()
    subset = samples[: min(num_images, len(samples))]

    detector = RegionDetector(det_cfg, device=str(resolved_dev))
    img_dets = []
    for s in tqdm(subset, desc="Detecting boxes for padding ablation"):
        dets = detector.detect(s.image)
        if dets:
            img_dets.append((s.image, dets))
    del detector
    _clear_cuda()

    cap_cfg = CaptionConfig(model_name=model_name, precision="fp16" if resolved_dev.type == "cuda" else "fp32", num_beams=3)
    captioner = VisionCaptioner(cap_cfg, device=str(resolved_dev))

    # Reference visual targets: evaluate each region caption against BOTH tight crop and padded crop
    rows: list[dict[str, Any]] = []
    cached_outputs: list[tuple[float, list[Image.Image], list[Image.Image], list[str]]] = []

    for delta in deltas:
        tight_crops: list[Image.Image] = []
        padded_crops: list[Image.Image] = []
        for img, dets in img_dets:
            for d in dets:
                t_crop, _ = crop_region(img, d.box, padding_ratio=0.0)
                p_crop, _ = crop_region(img, d.box, padding_ratio=delta)
                tight_crops.append(t_crop)
                padded_crops.append(p_crop)
        caps = captioner.caption_batch(padded_crops, batch_size=16)
        cached_outputs.append((delta, tight_crops, padded_crops, caps))

    del captioner
    _clear_cuda()

    if clip_evaluator is None:
        clip_evaluator = CLIPScoreEvaluator(device=str(resolved_dev))

    for delta, tight_crops, padded_crops, caps in cached_outputs:
        score_vs_tight = clip_evaluator.score_pairs(tight_crops, caps, batch_size=64)
        score_vs_padded = clip_evaluator.score_pairs(padded_crops, caps, batch_size=64)
        avg_len = float(np.mean([len(c.split()) for c in caps])) if caps else 0.0
        rows.append(
            {
                "padding_ratio": delta,
                "num_regions": len(caps),
                "avg_caption_words": round(avg_len, 2),
                "CLIPScore_vs_tight_box": score_vs_tight["CLIPScore"],
                "CLIPScore_vs_padded_crop": score_vs_padded["CLIPScore"],
            }
        )
    return rows


def run_full_benchmark_suite(
    config: PipelineConfig,
    output_dir: str | Path = "results/metrics",
    finetuned_checkpoint: str | Path | None = None,
    compare_blip: bool = True,
    max_eval_samples: int | None = None,
    region_bench_images: int = 60,
    padding_bench_images: int = 80,
) -> dict[str, Any]:
    """Run the complete Flickr8k evaluation and ablation suite and save JSON/CSV artifacts."""
    set_seed(config.seed)
    device = resolve_device(config.device)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_limit = config.evaluation.max_eval_samples if max_eval_samples is None else max_eval_samples
    print(f"[Benchmark] Loading Flickr8k test split (limit={eval_limit}) ...")
    test_samples = load_flickr8k_split(
        split="test",
        dataset_name=config.evaluation.dataset_name,
        cache_dir=config.evaluation.data_dir,
        max_samples=eval_limit,
    )
    print(f"[Benchmark] Loaded {len(test_samples)} held-out test images.")

    clip_eval = CLIPScoreEvaluator(
        model_name=config.evaluation.clip_model_name,
        device=str(device),
        weight=config.evaluation.clip_weight,
    )

    # 1. Model Comparison Table (ViT-GPT2 Zero-Shot, ViT-GPT2 Fine-Tuned, BLIP-Base Zero-Shot)
    model_results: list[dict[str, Any]] = []
    model_results.append(
        evaluate_captioner_on_split(
            model_name="nlpconnect/vit-gpt2-image-captioning",
            samples=test_samples,
            precision="fp16" if device.type == "cuda" else "fp32",
            num_beams=3,
            repetition_penalty=1.2,
            batch_size=config.evaluation.eval_batch_size,
            device=str(device),
            clip_evaluator=clip_eval,
            clip_batch_size=config.evaluation.clip_batch_size,
            label="ViT-GPT2 (Zero-Shot)",
            save_predictions_path=out_dir / "preds_vit_gpt2_zeroshot.json",
        )
    )

    primary_model = "nlpconnect/vit-gpt2-image-captioning"
    if finetuned_checkpoint and Path(finetuned_checkpoint).exists():
        primary_model = str(finetuned_checkpoint)
        model_results.append(
            evaluate_captioner_on_split(
                model_name=primary_model,
                samples=test_samples,
                precision="fp16" if device.type == "cuda" else "fp32",
                num_beams=3,
                repetition_penalty=1.2,
                batch_size=config.evaluation.eval_batch_size,
                device=str(device),
                clip_evaluator=clip_eval,
                clip_batch_size=config.evaluation.clip_batch_size,
                label="ViT-GPT2 (Fine-Tuned)",
                save_predictions_path=out_dir / "preds_vit_gpt2_finetuned.json",
            )
        )

    if compare_blip:
        model_results.append(
            evaluate_captioner_on_split(
                model_name="Salesforce/blip-image-captioning-base",
                samples=test_samples,
                precision="fp16" if device.type == "cuda" else "fp32",
                num_beams=3,
                repetition_penalty=1.2,
                batch_size=config.evaluation.eval_batch_size,
                device=str(device),
                clip_evaluator=clip_eval,
                clip_batch_size=config.evaluation.clip_batch_size,
                label="BLIP-Base (Zero-Shot)",
                save_predictions_path=out_dir / "preds_blip_base_zeroshot.json",
            )
        )

    # 2. Precision Ablation (FP32 vs FP16) on primary model
    precision_results: list[dict[str, Any]] = []
    precision_subset = test_samples[: min(500, len(test_samples))]
    for prec in (["fp32", "fp16"] if device.type == "cuda" else ["fp32"]):
        precision_results.append(
            evaluate_captioner_on_split(
                model_name=primary_model,
                samples=precision_subset,
                precision=prec,
                num_beams=3,
                repetition_penalty=1.2,
                batch_size=config.evaluation.eval_batch_size,
                device=str(device),
                clip_evaluator=clip_eval,
                clip_batch_size=config.evaluation.clip_batch_size,
                label=f"{prec.upper()} (B=3)",
            )
        )

    # 3. Decoding Strategy Ablation (Greedy B=1, Beam B=3, Beam B=5, alpha=1.0 vs 1.2)
    decoding_results: list[dict[str, Any]] = []
    decoding_configs = [
        (1, 1.0, "Greedy (B=1, α=1.0)"),
        (3, 1.0, "Beam-3 (B=3, α=1.0)"),
        (3, 1.2, "Beam-3 (B=3, α=1.2)"),
        (5, 1.2, "Beam-5 (B=5, α=1.2)"),
    ]
    decoding_subset = test_samples[: min(500, len(test_samples))]
    for beams, rep_pen, lbl in decoding_configs:
        decoding_results.append(
            evaluate_captioner_on_split(
                model_name=primary_model,
                samples=decoding_subset,
                precision="fp16" if device.type == "cuda" else "fp32",
                num_beams=beams,
                repetition_penalty=rep_pen,
                batch_size=config.evaluation.eval_batch_size,
                device=str(device),
                clip_evaluator=clip_eval,
                clip_batch_size=config.evaluation.clip_batch_size,
                label=lbl,
            )
        )

    # 4. Region Inference Efficiency (FP32/FP16 × Sequential/Batched)
    region_results = benchmark_region_inference(
        model_name=primary_model,
        samples=test_samples,
        detector_cfg=config.detector,
        device=str(device),
        num_images=region_bench_images,
        num_beams=3,
    )

    # 5. Spatial Padding Ablation (delta = 0.0, 0.10, 0.15, 0.25)
    padding_results = benchmark_padding_ablation(
        model_name=primary_model,
        samples=test_samples,
        deltas=(0.0, 0.10, 0.15, 0.25),
        detector_cfg=config.detector,
        clip_evaluator=clip_eval,
        device=str(device),
        num_images=padding_bench_images,
    )

    bundle = {
        "device_info": get_device_info(device),
        "dataset": config.evaluation.dataset_name,
        "num_test_samples": len(test_samples),
        "primary_model_for_ablations": primary_model,
        "model_comparison": model_results,
        "precision_ablation": precision_results,
        "decoding_ablation": decoding_results,
        "region_inference_benchmark": region_results,
        "padding_ablation": padding_results,
    }

    json_path = out_dir / "benchmark_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    # Export clean CSV tables for easy reporting
    pd.DataFrame(model_results).to_csv(out_dir / "model_comparison.csv", index=False)
    pd.DataFrame(precision_results).to_csv(out_dir / "precision_ablation.csv", index=False)
    pd.DataFrame(decoding_results).to_csv(out_dir / "decoding_ablation.csv", index=False)
    pd.DataFrame(region_results).to_csv(out_dir / "region_inference_benchmark.csv", index=False)
    pd.DataFrame(padding_results).to_csv(out_dir / "padding_ablation.csv", index=False)

    print(f"[Benchmark] Saved full summary to {json_path}")
    return bundle
