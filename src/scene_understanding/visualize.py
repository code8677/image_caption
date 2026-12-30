"""Visualization: side-by-side scene annotation renders and benchmark figures."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene_understanding.pipeline import SceneResult

# Accessible, high-contrast color palette for bounding boxes
BOX_PALETTE: list[tuple[int, int, int]] = [
    (230, 57, 70),    # coral red
    (42, 157, 143),   # teal
    (233, 196, 106),  # warm amber
    (69, 123, 157),   # steel blue
    (155, 93, 229),   # violet
    (241, 91, 181),   # magenta
    (0, 187, 249),    # cyan
    (254, 127, 45),   # orange
]


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a clean TrueType font with graceful fallback to PIL default font."""
    candidates = (
        ["DejaVuSans-Bold.ttf", "arialbd.ttf", "SegoeUI-Bold.ttf"]
        if bold
        else ["DejaVuSans.ttf", "arial.ttf", "SegoeUI.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_scene_annotation(
    image: Image.Image,
    result: SceneResult,
    output_path: str | Path | None = None,
    panel_width: int = 560,
    max_image_height: int = 700,
) -> Image.Image:
    """Render a crisp side-by-side visual annotation with boxes + caption cards."""
    base = image.convert("RGB")
    img_w, img_h = base.size

    # Scale image cleanly for visual balance while preserving aspect ratio
    target_w = 720
    scale = target_w / max(1, img_w)
    if img_h * scale > max_image_height:
        scale = max_image_height / max(1, img_h)
    disp_w = max(240, int(round(img_w * scale)))
    disp_h = max(200, int(round(img_h * scale)))
    annotated = base.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(annotated)

    font_tag = _load_font(14, bold=True)
    font_title = _load_font(18, bold=True)
    font_sub = _load_font(13, bold=True)
    font_body = _load_font(13, bold=False)
    font_small = _load_font(11, bold=False)

    # Draw bounding boxes + non-overlapping compact corner tags
    for idx, region in enumerate(result.regions):
        color = BOX_PALETTE[idx % len(BOX_PALETTE)]
        x1, y1, x2, y2 = [int(round(c * scale)) for c in region.box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        tag_text = f"[{region.region_id}] {region.label}" + ("*" if region.label_refined else "") + f" {region.score:.2f}"
        bbox = draw.textbbox((0, 0), tag_text, font=font_tag)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ty = y1 - th - 6 if y1 - th - 6 >= 0 else y1 + 2
        tx = max(0, min(x1, disp_w - tw - 10))
        draw.rectangle([tx, ty, tx + tw + 8, ty + th + 5], fill=color)
        draw.text((tx + 4, ty + 2), tag_text, fill=(255, 255, 255), font=font_tag)

    # Pre-measure right panel height so long region lists never clip
    margin = 20
    inner_w = panel_width - 2 * margin
    wrapped_global = textwrap.wrap(result.global_caption, width=54) or ["(no global caption)"]
    global_card_h = 54 + len(wrapped_global) * 20

    region_card_specs: list[tuple[Any, list[str], int]] = []
    regions_total_h = 0
    for region in result.regions:
        wrapped = textwrap.wrap(region.caption, width=56) or ["(no description)"]
        card_h = 40 + len(wrapped) * 18
        region_card_specs.append((region, wrapped, card_h))
        regions_total_h += card_h + 10

    if not region_card_specs:
        regions_total_h = 54

    content_h = margin + 34 + global_card_h + 24 + 26 + regions_total_h + 44
    canvas_h = max(disp_h + 2 * margin, content_h)
    canvas_w = disp_w + panel_width + 3 * margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(248, 250, 252))
    c_draw = ImageDraw.Draw(canvas)

    # Left: annotated image centered vertically with subtle border
    img_y = (canvas_h - disp_h) // 2
    c_draw.rounded_rectangle(
        [margin - 2, img_y - 2, margin + disp_w + 2, img_y + disp_h + 2],
        radius=6,
        outline=(203, 213, 225),
        width=2,
    )
    canvas.paste(annotated, (margin, img_y))

    # Right panel coordinates
    px = disp_w + 2 * margin
    py = margin

    c_draw.text((px, py), "Multimodal Scene Understanding", fill=(15, 23, 42), font=font_title)
    py += 30

    # Global caption card
    c_draw.rounded_rectangle(
        [px, py, px + inner_w, py + global_card_h],
        radius=8,
        fill=(30, 41, 59),
    )
    g_label = "GLOBAL SCENE CAPTION"
    if result.global_clip_score is not None:
        g_label += f"   |   CLIPScore: {result.global_clip_score:.3f}"
    c_draw.text((px + 14, py + 12), g_label, fill=(148, 163, 184), font=font_small)
    line_y = py + 34
    for line in wrapped_global:
        c_draw.text((px + 14, line_y), line, fill=(248, 250, 252), font=font_body)
        line_y += 20
    py += global_card_h + 20

    # Region captions header
    c_draw.text(
        (px, py),
        f"DENSE REGION CAPTIONS ({len(result.regions)})",
        fill=(71, 85, 105),
        font=font_sub,
    )
    py += 24

    if not region_card_specs:
        c_draw.rounded_rectangle(
            [px, py, px + inner_w, py + 44],
            radius=8,
            fill=(255, 255, 255),
            outline=(226, 232, 240),
        )
        c_draw.text(
            (px + 14, py + 14),
            "No objects passed the confidence threshold.",
            fill=(100, 116, 139),
            font=font_body,
        )
        py += 54
    else:
        for idx, (region, wrapped, card_h) in enumerate(region_card_specs):
            color = BOX_PALETTE[idx % len(BOX_PALETTE)]
            c_draw.rounded_rectangle(
                [px, py, px + inner_w, py + card_h],
                radius=8,
                fill=(255, 255, 255),
                outline=(226, 232, 240),
                width=1,
            )
            # Color swatch bar on left edge
            c_draw.rectangle([px, py + 6, px + 6, py + card_h - 6], fill=color)
            header = f"[{region.region_id}] {region.label.title()}  (conf={region.score:.2f})"
            if region.label_refined and region.original_label:
                header += f" [was {region.original_label}]"
            if region.clip_score is not None:
                header += f"  |  CLIP={region.clip_score:.3f}"
            c_draw.text((px + 16, py + 9), header, fill=(15, 23, 42), font=font_sub)
            ly = py + 30
            for line in wrapped:
                c_draw.text((px + 16, ly), line, fill=(51, 65, 85), font=font_body)
                ly += 18
            py += card_h + 10

    # Footer metadata
    total_ms = result.timings_ms.get("total", 0.0)
    short_model = Path(result.model_name).name if result.model_name else "model"
    footer = (
        f"Model: {short_model}  |  {result.precision.upper()}  |  B={result.num_beams}  |  "
        f"{total_ms:.0f} ms  |  VRAM: {result.peak_vram_mb:.0f} MiB"
    )
    c_draw.text((px, canvas_h - 26), footer, fill=(100, 116, 139), font=font_small)

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_p, quality=95)

    return canvas


def render_qualitative_grid(
    rendered_images: list[Image.Image],
    output_path: str | Path = "results/figures/qualitative_grid.png",
    cols: int = 2,
) -> Path:
    """Arrange several side-by-side annotated scenes into one publication showcase grid."""
    if not rendered_images:
        raise ValueError("rendered_images must not be empty")
    rows = int(np.ceil(len(rendered_images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10 * cols, 5.2 * rows), dpi=150)
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, img in zip(axes_arr, rendered_images):
        ax.imshow(np.asarray(img))
        ax.axis("off")
    for ax in axes_arr[len(rendered_images) :]:
        ax.axis("off")

    fig.tight_layout(pad=0.6)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return out


def generate_benchmark_charts(
    summary_json_path: str | Path = "results/metrics/benchmark_summary.json",
    training_history_path: str | Path | None = "results/metrics/training_history.json",
    figures_dir: str | Path = "results/figures",
) -> list[Path]:
    """Generate publication-quality evaluation & ablation charts from benchmark JSON."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    with Path(summary_json_path).open("r", encoding="utf-8") as f:
        data = json.load(f)

    colors = ["#264653", "#2a9d8f", "#e76f51", "#457b9d", "#9b5de5"]

    # 1. Model Comparison: BLEU-1..4, ROUGE-L | CIDEr | CLIPScore
    models = data.get("model_comparison", [])
    if models:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
        labels = [m["label"] for m in models]
        x = np.arange(len(labels))

        # Panel A: N-gram / LCS metrics
        ax = axes[0]
        w = 0.16
        metric_keys = ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L"]
        for i, mk in enumerate(metric_keys):
            vals = [m[mk] for m in models]
            ax.bar(x + (i - 2) * w, vals, width=w, label=mk, color=colors[i % len(colors)])
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("Score (0–1)")
        ax.set_title("Syntactic & LCS Metrics (Flickr8k Test)", fontweight="bold")
        ax.legend(fontsize=8, ncol=2, frameon=False)
        ax.set_ylim(0, max(0.85, max(m["BLEU-1"] for m in models) * 1.25))

        # Panel B: CIDEr-D
        ax = axes[1]
        cider_vals = [m["CIDEr"] for m in models]
        bars = ax.bar(x, cider_vals, width=0.52, color=colors[: len(models)])
        for b, v in zip(bars, cider_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("CIDEr-D Score")
        ax.set_title("Consensus Metric (CIDEr-D)", fontweight="bold")
        ax.set_ylim(0, max(cider_vals) * 1.22 if cider_vals else 1.0)

        # Panel C: CLIPScore
        ax = axes[2]
        clip_vals = [m["CLIPScore"] or 0.0 for m in models]
        bars = ax.bar(x, clip_vals, width=0.52, color=colors[: len(models)])
        for b, v in zip(bars, clip_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
        ax.set_ylabel("CLIPScore (w=2.5)")
        ax.set_title("Reference-Free Semantic Alignment", fontweight="bold")
        ax.set_ylim(0, max(clip_vals) * 1.22 if clip_vals else 1.0)

        fig.suptitle(
            f"Global Image Captioning Benchmarks on Flickr8k Test Split (n={data.get('num_test_samples', '?')})",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        p = out_dir / "model_comparison.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

    # 2. Precision Ablation: FP32 vs FP16 (Latency & Peak VRAM)
    prec_rows = data.get("precision_ablation", [])
    if len(prec_rows) >= 1:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
        p_labels = [r["label"] for r in prec_rows]
        px = np.arange(len(p_labels))

        lat_vals = [r["latency_ms_per_img"] for r in prec_rows]
        b1 = axes[0].bar(px, lat_vals, width=0.45, color=["#457b9d", "#2a9d8f"][: len(prec_rows)])
        for b, v in zip(b1, lat_vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + max(lat_vals) * 0.02, f"{v:.1f} ms", ha="center", fontweight="bold")
        axes[0].set_xticks(px)
        axes[0].set_xticklabels(p_labels)
        axes[0].set_ylabel("Latency (ms / image)")
        axes[0].set_title("Global Captioning Latency", fontweight="bold")
        axes[0].set_ylim(0, max(lat_vals) * 1.25)

        vram_vals = [r["peak_vram_mb"] for r in prec_rows]
        b2 = axes[1].bar(px, vram_vals, width=0.45, color=["#264653", "#e76f51"][: len(prec_rows)])
        for b, v in zip(b2, vram_vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + max(vram_vals) * 0.02, f"{v:.0f} MiB", ha="center", fontweight="bold")
        axes[1].set_xticks(px)
        axes[1].set_xticklabels(p_labels)
        axes[1].set_ylabel("Peak VRAM (MiB)")
        axes[1].set_title("Peak GPU Memory Usage", fontweight="bold")
        axes[1].set_ylim(0, max(vram_vals) * 1.25 if max(vram_vals) > 0 else 100)

        fig.suptitle("Mixed-Precision Inference Efficiency: FP32 vs. FP16", fontsize=12, fontweight="bold", y=1.02)
        fig.tight_layout()
        p = out_dir / "precision_latency_vram.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

    # 3. Decoding Strategy Ablation (Accuracy vs Latency)
    dec_rows = data.get("decoding_ablation", [])
    if dec_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
        d_labels = [r["label"] for r in dec_rows]
        lat = [r["latency_ms_per_img"] for r in dec_rows]
        cider = [r["CIDEr"] for r in dec_rows]
        b4 = [r["BLEU-4"] for r in dec_rows]

        sc = axes[0].scatter(lat, cider, s=160, c=colors[: len(dec_rows)], zorder=4, edgecolors="white", linewidths=1.5)
        for lbl, lx, cy in zip(d_labels, lat, cider):
            axes[0].annotate(lbl, (lx, cy), xytext=(6, 6), textcoords="offset points", fontsize=8.5)
        axes[0].set_xlabel("Latency (ms / image)")
        axes[0].set_ylabel("CIDEr-D Score")
        axes[0].set_title("Accuracy–Latency Trade-off (CIDEr-D)", fontweight="bold")

        dx = np.arange(len(d_labels))
        w = 0.34
        axes[1].bar(dx - w / 2, b4, width=w, label="BLEU-4", color="#457b9d")
        axes[1].bar(dx + w / 2, [r["ROUGE-L"] for r in dec_rows], width=w, label="ROUGE-L", color="#2a9d8f")
        axes[1].set_xticks(dx)
        axes[1].set_xticklabels(d_labels, rotation=15, ha="right", fontsize=8.5)
        axes[1].set_ylabel("Score")
        axes[1].set_title("Decoding Strategy Quality Comparison", fontweight="bold")
        axes[1].set_ylim(0, 0.60)
        axes[1].legend(frameon=False, loc="upper center", ncol=2)

        fig.suptitle("Decoding Strategy Ablation: Greedy vs. Beam Search", fontsize=12, fontweight="bold", y=1.02)
        fig.tight_layout()
        p = out_dir / "decoding_ablation.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

    # 4. Region Inference Efficiency (Stacked breakdown + speedup)
    reg_rows = data.get("region_inference_benchmark", [])
    if reg_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
        modes = [r["mode"] for r in reg_rows]
        rx = np.arange(len(modes))
        g_ms = np.array([r["global_ms"] for r in reg_rows])
        d_ms = np.array([r["detect_ms"] for r in reg_rows])
        r_ms = np.array([r["region_ms"] for r in reg_rows])

        axes[0].bar(rx, g_ms, width=0.52, label="Global Caption", color="#264653")
        axes[0].bar(rx, d_ms, width=0.52, bottom=g_ms, label="Faster R-CNN Detect", color="#e9c46a")
        axes[0].bar(rx, r_ms, width=0.52, bottom=g_ms + d_ms, label="Dense Region Captions", color="#e76f51")
        for xi, tot in zip(rx, g_ms + d_ms + r_ms):
            axes[0].text(xi, tot + 12, f"{tot:.0f} ms", ha="center", fontsize=9, fontweight="bold")
        axes[0].set_xticks(rx)
        axes[0].set_xticklabels(modes, rotation=12, ha="right", fontsize=9)
        axes[0].set_ylabel("Mean Latency (ms / image)")
        axes[0].set_title("End-to-End Stage Latency Breakdown", fontweight="bold")
        axes[0].legend(frameon=False, fontsize=8.0, loc="upper center", ncol=2)
        axes[0].set_ylim(0, max(g_ms + d_ms + r_ms) * 1.30)

        sp_r = [r.get("region_speedup", 1.0) for r in reg_rows]
        sp_t = [r.get("total_speedup", 1.0) for r in reg_rows]
        w = 0.34
        axes[1].bar(rx - w / 2, sp_r, width=w, label="Region Decoding Speedup", color="#e76f51")
        axes[1].bar(rx + w / 2, sp_t, width=w, label="End-to-End Speedup", color="#2a9d8f")
        for xi, sr, st in zip(rx, sp_r, sp_t):
            axes[1].text(xi - w / 2, sr + 0.05, f"{sr:.2f}x", ha="center", fontsize=8.5)
            axes[1].text(xi + w / 2, st + 0.05, f"{st:.2f}x", ha="center", fontsize=8.5)
        axes[1].set_xticks(rx)
        axes[1].set_xticklabels(modes, rotation=12, ha="right", fontsize=9)
        axes[1].set_ylabel("Speedup vs. FP32 Sequential")
        axes[1].set_title("Optimization Speedup", fontweight="bold")
        axes[1].legend(frameon=False, fontsize=8.5)
        axes[1].set_ylim(0, max(max(sp_r), max(sp_t)) * 1.25)

        fig.suptitle("Dense Region Captioning: Precision & Batching Optimization", fontsize=12, fontweight="bold", y=1.02)
        fig.tight_layout()
        p = out_dir / "region_batching_speedup.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

    # 5. Spatial Padding Ablation
    pad_rows = data.get("padding_ablation", [])
    if pad_rows:
        fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=160)
        deltas = [r["padding_ratio"] for r in pad_rows]
        tight_s = [r["CLIPScore_vs_tight_box"] for r in pad_rows]
        padded_s = [r["CLIPScore_vs_padded_crop"] for r in pad_rows]
        ax.plot(deltas, tight_s, marker="o", linewidth=2.2, color="#264653", label="CLIPScore vs. tight box")
        ax.plot(deltas, padded_s, marker="s", linewidth=2.2, color="#e76f51", label="CLIPScore vs. padded crop")
        for d, ts, ps in zip(deltas, tight_s, padded_s):
            ax.annotate(f"{ts:.3f}", (d, ts), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5)
        ax.set_xlabel("Spatial Padding Ratio δ")
        ax.set_ylabel("Mean Region CLIPScore")
        ax.set_title("Granularity vs. Context: Spatial Padding Ablation", fontweight="bold")
        ax.set_xticks(deltas)
        ax.legend(frameon=False)
        fig.tight_layout()
        p = out_dir / "padding_ablation.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(p)

    # 6. Training Curves (if history exists)
    if training_history_path and Path(training_history_path).exists():
        with Path(training_history_path).open("r", encoding="utf-8") as f:
            hist_data = json.load(f)
        history = hist_data.get("history", [])
        if len(history) >= 2:
            epochs = [h["epoch"] for h in history]
            val_loss = [h["val_loss"] for h in history]
            tr_epochs = [h["epoch"] for h in history if h["train_loss"] is not None]
            tr_loss = [h["train_loss"] for h in history if h["train_loss"] is not None]
            val_cider = [h["val_metrics"]["CIDEr"] for h in history]
            val_b4 = [h["val_metrics"]["BLEU-4"] for h in history]

            fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), dpi=160)
            if tr_loss:
                axes[0].plot(tr_epochs, tr_loss, marker="o", linewidth=2.2, color="#e76f51", label="Train Loss")
            axes[0].plot(epochs, val_loss, marker="s", linewidth=2.2, color="#264653", label="Val Loss")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Cross-Entropy Loss")
            axes[0].set_title("Fine-Tuning Loss Progression", fontweight="bold")
            axes[0].set_xticks(epochs)
            axes[0].legend(frameon=False)

            axes[1].plot(epochs, val_cider, marker="o", linewidth=2.2, color="#2a9d8f", label="Val CIDEr-D")
            ax2 = axes[1].twinx()
            ax2.plot(epochs, val_b4, marker="^", linewidth=2.0, linestyle="--", color="#457b9d", label="Val BLEU-4")
            ax2.spines["top"].set_visible(False)
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("CIDEr-D", color="#2a9d8f")
            ax2.set_ylabel("BLEU-4", color="#457b9d")
            axes[1].set_title("Validation Metric Progression (n=250)", fontweight="bold")
            axes[1].set_xticks(epochs)

            lines1, lbl1 = axes[1].get_legend_handles_labels()
            lines2, lbl2 = ax2.get_legend_handles_labels()
            axes[1].legend(lines1 + lines2, lbl1 + lbl2, frameon=False, loc="lower right")

            fig.suptitle("ViT-GPT2 Fine-Tuning on Flickr8k Train Split", fontsize=12, fontweight="bold", y=1.02)
            fig.tight_layout()
            p = out_dir / "training_curves.png"
            fig.savefig(p, bbox_inches="tight")
            plt.close(fig)
            saved.append(p)

    return saved
