"""Unified command-line interface for Multimodal Scene Understanding."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scene_understanding.benchmark import evaluate_captioner_on_split, run_full_benchmark_suite
from scene_understanding.config import PipelineConfig
from scene_understanding.data import (
    load_flickr8k_split,
    save_dataset_manifest,
    verify_split_disjointness,
)
from scene_understanding.metrics import CLIPScoreEvaluator
from scene_understanding.pipeline import SceneUnderstandingPipeline
from scene_understanding.train import train_vit_gpt2
from scene_understanding.train_peft import train_vit_gpt2_peft
from scene_understanding.utils import set_seed
from scene_understanding.visualize import (
    generate_benchmark_charts,
    render_qualitative_grid,
    render_scene_annotation,
)


def _load_cfg(config_path: str | None) -> PipelineConfig:
    if config_path and Path(config_path).exists():
        return PipelineConfig.from_yaml(config_path)
    default_yaml = Path("configs/default.yaml")
    if default_yaml.exists():
        return PipelineConfig.from_yaml(default_yaml)
    return PipelineConfig()


def cmd_download_data(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    print(f"[Data] Downloading {cfg.evaluation.dataset_name} into {cfg.evaluation.data_dir} ...")
    tr = load_flickr8k_split("train", cfg.evaluation.dataset_name, cfg.evaluation.data_dir)
    va = load_flickr8k_split("validation", cfg.evaluation.dataset_name, cfg.evaluation.data_dir)
    te = load_flickr8k_split("test", cfg.evaluation.dataset_name, cfg.evaluation.data_dir)
    manifest = verify_split_disjointness(tr, va, te)
    manifest["dataset_name"] = cfg.evaluation.dataset_name
    manifest["sample_captions_test0"] = te[0].captions if te else []
    out = save_dataset_manifest(manifest)
    print(f"[Data] Ready: train={manifest['train_count']}, val={manifest['val_count']}, test={manifest['test_count']}")
    print(f"[Data] Manifest written to {out}")


def cmd_predict(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    if args.model:
        cfg.captioner.model_name = args.model
    if args.precision:
        cfg.captioner.precision = args.precision
        cfg.detector.precision = args.precision
    if args.beams is not None:
        cfg.captioner.num_beams = args.beams
    if args.padding is not None:
        cfg.detector.padding_ratio = args.padding
    if args.threshold is not None:
        cfg.detector.score_threshold = args.threshold
    if args.max_regions is not None:
        cfg.detector.max_regions = args.max_regions
    if args.sequential:
        cfg.captioner.batched_regions = False

    pipeline = SceneUnderstandingPipeline(cfg)
    result, image = pipeline.analyze(args.image, score_with_clip=args.clip_score)
    print(result.format_text_report())

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "url_image" if str(args.image).startswith(("http://", "https://")) else Path(args.image).stem
    img_out = out_dir / f"{stem}_annotated.png"
    json_out = out_dir / f"{stem}_result.json"

    render_scene_annotation(image, result, output_path=img_out)
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)

    print(f"Saved annotated image: {img_out}")
    print(f"Saved structured JSON: {json_out}")


def cmd_batch(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    if args.model:
        cfg.captioner.model_name = args.model
    if args.precision:
        cfg.captioner.precision = args.precision
    if args.beams is not None:
        cfg.captioner.num_beams = args.beams

    in_dir = Path(args.input_dir)
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    img_paths = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in exts)
    if not img_paths:
        raise FileNotFoundError(f"No images found in {in_dir}")

    pipeline = SceneUnderstandingPipeline(cfg)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = []
    rendered = []

    for p in img_paths:
        res, img = pipeline.analyze(p, score_with_clip=args.clip_score)
        print("-" * 60)
        print(res.format_text_report())
        annotated = render_scene_annotation(img, res, output_path=out_dir / f"{p.stem}_annotated.png")
        rendered.append(annotated)
        all_results.append(res.to_dict())

    with (out_dir / "batch_results.json").open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    if args.make_grid:
        render_qualitative_grid(rendered[:6], output_path=out_dir / "qualitative_grid.png")


def cmd_train(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    if args.output_dir:
        cfg.training.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.lr is not None:
        cfg.training.learning_rate = args.lr
    if args.captions_per_image is not None:
        cfg.training.captions_per_image = args.captions_per_image

    train_vit_gpt2(
        cfg,
        base_model=args.base_model,
        epochs=args.epochs,
        captions_per_image=args.captions_per_image,
        save_history_path=args.history_out,
    )


def cmd_train_peft(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    train_vit_gpt2_peft(
        cfg,
        method=args.method,
        base_model=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        learning_rate=args.lr,
        captions_per_image=args.captions_per_image,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        save_history_path=args.history_out,
    )


def cmd_eval(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    set_seed(cfg.seed)
    samples = load_flickr8k_split(
        split=args.split,
        dataset_name=cfg.evaluation.dataset_name,
        cache_dir=cfg.evaluation.data_dir,
        max_samples=args.max_samples,
    )
    clip_eval = (
        CLIPScoreEvaluator(model_name=cfg.evaluation.clip_model_name, device=cfg.device)
        if not args.no_clip
        else None
    )
    res = evaluate_captioner_on_split(
        model_name=args.model or cfg.captioner.model_name,
        samples=samples,
        precision=args.precision or cfg.captioner.precision,
        num_beams=args.beams if args.beams is not None else cfg.captioner.num_beams,
        repetition_penalty=args.rep_penalty,
        batch_size=args.batch_size or cfg.evaluation.eval_batch_size,
        device=cfg.device,
        clip_evaluator=clip_eval,
        save_predictions_path=args.output,
    )
    print(json.dumps(res, indent=2))


def cmd_benchmark(args: argparse.Namespace) -> None:
    cfg = _load_cfg(args.config)
    run_full_benchmark_suite(
        config=cfg,
        output_dir=args.output_dir,
        finetuned_checkpoint=args.finetuned_checkpoint,
        compare_blip=not args.no_blip,
        max_eval_samples=args.max_samples,
        region_bench_images=args.region_images,
        padding_bench_images=args.padding_images,
    )
    if args.charts:
        saved = generate_benchmark_charts(
            summary_json_path=Path(args.output_dir) / "benchmark_summary.json",
            training_history_path=Path(args.output_dir) / "training_history.json",
            figures_dir=args.figures_dir,
        )
        print(f"[Charts] Generated {len(saved)} figures in {args.figures_dir}")


def cmd_charts(args: argparse.Namespace) -> None:
    saved = generate_benchmark_charts(
        summary_json_path=args.summary,
        training_history_path=args.history,
        figures_dir=args.output_dir,
    )
    for p in saved:
        print(f"Saved chart: {p}")


def cmd_showcase(args: argparse.Namespace) -> None:
    """Run dense scene understanding on diverse Flickr8k test images and save a showcase grid."""
    cfg = _load_cfg(args.config)
    if args.model:
        cfg.captioner.model_name = args.model
    if args.precision:
        cfg.captioner.precision = args.precision
        cfg.detector.precision = args.precision

    samples = load_flickr8k_split(
        split="test",
        dataset_name=cfg.evaluation.dataset_name,
        cache_dir=cfg.evaluation.data_dir,
        max_samples=max(args.indices) + 1,
    )
    pipeline = SceneUnderstandingPipeline(cfg)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    manifest = []

    for idx in args.indices:
        s = samples[idx]
        res, img = pipeline.analyze(s.image, score_with_clip=True)
        res.source = f"flickr8k_test_{idx:04d} ({s.image_id})"
        print("=" * 70)
        print(res.format_text_report())
        print(f"  Human ref[0]: {s.captions[0]}")
        canvas = render_scene_annotation(
            img, res, output_path=out_dir / f"sample_{idx:04d}_annotated.png"
        )
        rendered.append(canvas)
        rec = res.to_dict()
        rec["human_references"] = s.captions
        manifest.append(rec)

    grid_path = render_qualitative_grid(rendered, output_path=args.grid_path, cols=2)
    with (out_dir / "showcase_results.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved showcase grid: {grid_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scene-understand",
        description="Multimodal Scene Understanding: ViT Global + Faster R-CNN Dense Region Captioning",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-data", help="Download and verify Flickr8k standard splits.")
    p_dl.set_defaults(func=cmd_download_data)

    p_pred = sub.add_parser("predict", help="Run global + dense region captioning on one image/URL.")
    p_pred.add_argument("image", type=str, help="Local image path or HTTP(S) URL.")
    p_pred.add_argument("--model", type=str, default=None)
    p_pred.add_argument("--precision", choices=["fp32", "fp16"], default=None)
    p_pred.add_argument("--beams", type=int, default=None)
    p_pred.add_argument("--padding", type=float, default=None)
    p_pred.add_argument("--threshold", type=float, default=None)
    p_pred.add_argument("--max-regions", type=int, default=None)
    p_pred.add_argument("--sequential", action="store_true")
    p_pred.add_argument("--clip-score", action="store_true", help="Compute per-caption CLIPScore.")
    p_pred.add_argument("--output-dir", type=str, default="results/predictions")
    p_pred.set_defaults(func=cmd_predict)

    p_batch = sub.add_parser("batch", help="Annotate all images in a folder.")
    p_batch.add_argument("input_dir", type=str)
    p_batch.add_argument("--model", type=str, default=None)
    p_batch.add_argument("--precision", choices=["fp32", "fp16"], default=None)
    p_batch.add_argument("--beams", type=int, default=None)
    p_batch.add_argument("--clip-score", action="store_true")
    p_batch.add_argument("--make-grid", action="store_true")
    p_batch.add_argument("--output-dir", type=str, default="results/predictions")
    p_batch.set_defaults(func=cmd_batch)

    p_tr = sub.add_parser("train", help="Fine-tune ViT-GPT2 on Flickr8k train split.")
    p_tr.add_argument("--base-model", type=str, default=None)
    p_tr.add_argument("--output-dir", type=str, default=None)
    p_tr.add_argument("--epochs", type=int, default=None)
    p_tr.add_argument("--batch-size", type=int, default=None)
    p_tr.add_argument("--lr", type=float, default=None)
    p_tr.add_argument("--captions-per-image", type=int, default=None)
    p_tr.add_argument("--history-out", type=str, default="results/metrics/training_history.json")
    p_tr.set_defaults(func=cmd_train)

    p_peft = sub.add_parser("train-peft", help="Fine-tune ViT-GPT2 with LoRA or QLoRA (4-bit NF4).")
    p_peft.add_argument("--method", choices=["lora", "qlora"], required=True)
    p_peft.add_argument("--base-model", type=str, default=None)
    p_peft.add_argument("--output-dir", type=str, default=None)
    p_peft.add_argument("--epochs", type=int, default=3)
    p_peft.add_argument("--batch-size", type=int, default=24)
    p_peft.add_argument("--grad-accum", type=int, default=2)
    p_peft.add_argument("--lr", type=float, default=2e-4)
    p_peft.add_argument("--captions-per-image", type=int, default=3)
    p_peft.add_argument("--lora-r", type=int, default=16)
    p_peft.add_argument("--lora-alpha", type=int, default=32)
    p_peft.add_argument("--history-out", type=str, default=None)
    p_peft.set_defaults(func=cmd_train_peft)

    p_ev = sub.add_parser("eval", help="Evaluate one captioner on a Flickr8k split.")
    p_ev.add_argument("--split", choices=["train", "validation", "test"], default="test")
    p_ev.add_argument("--model", type=str, default=None)
    p_ev.add_argument("--precision", choices=["fp32", "fp16"], default=None)
    p_ev.add_argument("--beams", type=int, default=None)
    p_ev.add_argument("--rep-penalty", type=float, default=1.2)
    p_ev.add_argument("--batch-size", type=int, default=None)
    p_ev.add_argument("--max-samples", type=int, default=1000)
    p_ev.add_argument("--no-clip", action="store_true")
    p_ev.add_argument("--output", type=str, default=None)
    p_ev.set_defaults(func=cmd_eval)

    p_bm = sub.add_parser("benchmark", help="Run full Flickr8k evaluation & ablation suite.")
    p_bm.add_argument("--finetuned-checkpoint", type=str, default="checkpoints/vit-gpt2-flickr8k")
    p_bm.add_argument("--output-dir", type=str, default="results/metrics")
    p_bm.add_argument("--figures-dir", type=str, default="results/figures")
    p_bm.add_argument("--max-samples", type=int, default=1000)
    p_bm.add_argument("--region-images", type=int, default=60)
    p_bm.add_argument("--padding-images", type=int, default=80)
    p_bm.add_argument("--no-blip", action="store_true")
    p_bm.add_argument("--charts", action="store_true")
    p_bm.set_defaults(func=cmd_benchmark)

    p_ch = sub.add_parser("charts", help="Regenerate benchmark charts from saved JSON.")
    p_ch.add_argument("--summary", type=str, default="results/metrics/benchmark_summary.json")
    p_ch.add_argument("--history", type=str, default="results/metrics/training_history.json")
    p_ch.add_argument("--output-dir", type=str, default="results/figures")
    p_ch.set_defaults(func=cmd_charts)

    p_sh = sub.add_parser("showcase", help="Render qualitative annotated showcase grid from Flickr8k test.")
    p_sh.add_argument("--model", type=str, default=None)
    p_sh.add_argument("--precision", choices=["fp32", "fp16"], default=None)
    p_sh.add_argument("--indices", type=int, nargs="+", default=[0, 12, 45, 78])
    p_sh.add_argument("--output-dir", type=str, default="results/predictions/showcase")
    p_sh.add_argument("--grid-path", type=str, default="results/figures/qualitative_grid.png")
    p_sh.set_defaults(func=cmd_showcase)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
