"""FastAPI backend & interactive Web UI server for Multimodal Scene Understanding."""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

# Default to offline HF mode so local cached models/datasets load instantaneously
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from scene_understanding.captioner import VisionCaptioner
from scene_understanding.config import CaptionConfig, DetectorConfig, PipelineConfig
from scene_understanding.data import Flickr8kSample, load_flickr8k_split
from scene_understanding.detector import RegionDetector, crop_region
from scene_understanding.metrics import CLIPScoreEvaluator
from scene_understanding.pipeline import SceneUnderstandingPipeline
from scene_understanding.utils import get_device_info, load_image, resolve_device
from scene_understanding.visualize import render_scene_annotation

app = FastAPI(
    title="Multimodal Scene Understanding Studio",
    version="1.0.0",
)

# Mount static frontend and generated benchmark figures
WEB_DIR = PROJECT_ROOT / "web"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
WEB_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

# Available captioning backbones presented in the UI
AVAILABLE_MODELS: list[dict[str, str]] = [
    {
        "id": "Salesforce/blip-image-captioning-large",
        "key": "blip-large-zeroshot",
        "label": "BLIP-Large (384×384, High-Res)",
        "badge": "Best General",
        "description": "High-resolution ViT-Large + cross-attention decoder — best on real-world photos",
    },
]
_FINETUNED_DIR = PROJECT_ROOT / "checkpoints" / "vit-gpt2-flickr8k"
if _FINETUNED_DIR.exists():
    AVAILABLE_MODELS.append(
        {
            "id": str(_FINETUNED_DIR),
            "key": "vit-gpt2-finetuned",
            "label": "ViT-GPT2 (Full Fine-Tuned)",
            "badge": "Best Flickr8k",
            "description": "Full FT Epoch 2 — BLEU-4: 0.260, CIDEr-D: 0.636, CLIP: 0.746",
        }
    )
_LORA_DIR = PROJECT_ROOT / "checkpoints" / "vit-gpt2-flickr8k-lora"
if _LORA_DIR.exists():
    AVAILABLE_MODELS.append(
        {
            "id": str(_LORA_DIR),
            "key": "vit-gpt2-lora",
            "label": "ViT-GPT2 (LoRA, 1.48% params)",
            "badge": "LoRA",
            "description": "LoRA r=16 (13.5 MiB adapter) — BLEU-4: 0.250, CIDEr-D: 0.599, CLIP: 0.738",
        }
    )
_QLORA_DIR = PROJECT_ROOT / "checkpoints" / "vit-gpt2-flickr8k-qlora"
if _QLORA_DIR.exists():
    AVAILABLE_MODELS.append(
        {
            "id": str(_QLORA_DIR),
            "key": "vit-gpt2-qlora",
            "label": "ViT-GPT2 (QLoRA 4-bit, 1.48% params)",
            "badge": "QLoRA",
            "description": "4-bit NF4 double-quant r=16 (13.5 MiB) — BLEU-4: 0.237, CIDEr-D: 0.599, CLIP: 0.735",
        }
    )
AVAILABLE_MODELS.extend(
    [
        {
            "id": "nlpconnect/vit-gpt2-image-captioning",
            "key": "vit-gpt2-zeroshot",
            "label": "ViT-GPT2 (Zero-Shot Pretrained)",
            "badge": "Baseline",
            "description": "Original COCO-pretrained ViT + GPT-2 — BLEU-4: 0.172, CIDEr-D: 0.420",
        },
        {
            "id": "Salesforce/blip-image-captioning-base",
            "key": "blip-base-zeroshot",
            "label": "BLIP-Base (Zero-Shot)",
            "badge": "VLM",
            "description": "BLIP ViT-B/16 encoder-decoder — BLEU-4: 0.245, CIDEr-D: 0.455",
        },
    ]
)

MODEL_KEY_TO_ENTRY = {m["key"]: m for m in AVAILABLE_MODELS}
MODEL_ID_TO_ENTRY = {m["id"]: m for m in AVAILABLE_MODELS}


def _resolve_model_id(name_or_key: str) -> str:
    if name_or_key in MODEL_KEY_TO_ENTRY:
        return MODEL_KEY_TO_ENTRY[name_or_key]["id"]
    if name_or_key in MODEL_ID_TO_ENTRY:
        return name_or_key
    # Allow explicit local checkpoint path inside project
    candidate = Path(name_or_key)
    if candidate.exists():
        return str(candidate)
    raise HTTPException(status_code=400, detail=f"Unknown model: {name_or_key}")


def _pil_to_data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 88) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _make_thumb(img: Image.Image, max_side: int = 240) -> Image.Image:
    copy = img.convert("RGB").copy()
    copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return copy


class _RuntimeState:
    """Thread-safe lazy cache for models and the Flickr8k test split."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.device = resolve_device("auto")
        self.captioner: VisionCaptioner | None = None
        self.captioner_key: tuple[str, str] | None = None
        self.detector: RegionDetector | None = None
        self.detector_precision: str | None = None
        self.clip_eval: CLIPScoreEvaluator | None = None
        self.label_refiner = None
        self.test_samples: list[Flickr8kSample] | None = None

    def get_captioner(self, model_id: str, precision: str) -> VisionCaptioner:
        key = (model_id, precision)
        if self.captioner is not None and self.captioner_key == key:
            return self.captioner
        if self.captioner is not None:
            del self.captioner
            self.captioner = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        cfg = CaptionConfig(
            model_name=model_id,
            precision="fp16" if precision == "fp16" else "fp32",
        )
        self.captioner = VisionCaptioner(cfg, device=str(self.device))
        self.captioner_key = key
        return self.captioner

    def get_detector(self, precision: str) -> RegionDetector:
        if self.detector is not None and self.detector_precision == precision:
            return self.detector
        if self.detector is not None:
            del self.detector
            self.detector = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        cfg = DetectorConfig(precision="fp16" if precision == "fp16" else "fp32")
        self.detector = RegionDetector(cfg, device=str(self.device))
        self.detector_precision = precision
        return self.detector

    def get_clip_evaluator(self) -> CLIPScoreEvaluator:
        if self.clip_eval is None:
            self.clip_eval = CLIPScoreEvaluator(
                model_name="openai/clip-vit-base-patch32",
                device=str(self.device),
                weight=2.5,
            )
        return self.clip_eval

    def get_label_refiner(self):
        if self.label_refiner is None:
            from scene_understanding.relabel import CLIPLabelRefiner

            self.label_refiner = CLIPLabelRefiner(self.get_clip_evaluator())
        return self.label_refiner

    def get_test_samples(self) -> list[Flickr8kSample]:
        if self.test_samples is None:
            self.test_samples = load_flickr8k_split(
                split="test",
                dataset_name="jxie/flickr8k",
                cache_dir=PROJECT_ROOT / "data" / "flickr8k",
                max_samples=1000,
            )
        return self.test_samples


STATE = _RuntimeState()


def _resolve_input_image(
    file: UploadFile | None,
    image_url: str | None,
    sample_index: int | None,
) -> tuple[Image.Image, str, list[str] | None]:
    """Load RGB PIL image from upload, URL, or Flickr8k test split index."""
    if sample_index is not None:
        samples = STATE.get_test_samples()
        if not (0 <= sample_index < len(samples)):
            raise HTTPException(
                status_code=404,
                detail=f"sample_index {sample_index} out of range (0..{len(samples) - 1})",
            )
        s = samples[sample_index]
        return s.image.convert("RGB"), f"flickr8k_test_{sample_index:04d}", s.captions

    if file is not None and file.filename:
        raw = file.file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
        return img, file.filename, None

    if image_url and image_url.strip():
        url = image_url.strip()
        if url.startswith("blob:"):
            raise HTTPException(
                status_code=400,
                detail="Browser 'blob:' URLs only exist inside your tab and cannot be downloaded by the server. Please save and upload the image instead.",
            )
        if not url.startswith(("http://", "https://", "data:image/")):
            raise HTTPException(
                status_code=400,
                detail="URL must start with http://, https://, or data:image/",
            )
        try:
            img = load_image(url, timeout=20)
        except Exception as exc:
            print(f"[URL LOAD ERROR] url={url[:180]} | error={exc}", flush=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        label = "data:image (embedded)" if url.startswith("data:image/") else url
        return img, label, None

    raise HTTPException(
        status_code=400,
        detail="Provide an uploaded image file, image_url, or sample_index.",
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    info = get_device_info(STATE.device)
    info["models"] = AVAILABLE_MODELS
    info["loaded_model"] = STATE.captioner_key[0] if STATE.captioner_key else None
    info["loaded_precision"] = STATE.captioner_key[1] if STATE.captioner_key else None
    info["dataset_cached"] = (PROJECT_ROOT / "data" / "flickr8k").exists()
    info["benchmarks_available"] = (METRICS_DIR / "benchmark_summary.json").exists()
    return info


@app.get("/api/samples")
def list_samples(
    offset: int = Query(0, ge=0),
    limit: int = Query(12, ge=1, le=48),
) -> dict[str, Any]:
    with STATE.lock:
        samples = STATE.get_test_samples()
        total = len(samples)
        slice_items = samples[offset : offset + limit]
        items = []
        for i, s in enumerate(slice_items):
            idx = offset + i
            items.append(
                {
                    "index": idx,
                    "image_id": s.image_id,
                    "width": s.image.width,
                    "height": s.image.height,
                    "captions": s.captions,
                    "thumbnail": _pil_to_data_url(_make_thumb(s.image, 220), fmt="JPEG", quality=82),
                }
            )
    return {"total": total, "offset": offset, "limit": limit, "items": items}


@app.get("/api/samples/{sample_index}/image")
def get_sample_image(sample_index: int) -> Response:
    with STATE.lock:
        samples = STATE.get_test_samples()
        if not (0 <= sample_index < len(samples)):
            raise HTTPException(status_code=404, detail="Sample index out of range")
        img = samples[sample_index].image.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
    return Response(content=buf.getvalue(), media_type="image/jpeg")


@app.post("/api/analyze")
def analyze_scene(
    file: UploadFile | None = File(default=None),
    image_url: str | None = Form(default=None),
    sample_index: int | None = Form(default=None),
    model: str = Form(default="blip-large-zeroshot"),
    precision: str = Form(default="fp16"),
    num_beams: int = Form(default=3),
    repetition_penalty: float = Form(default=1.2),
    max_new_tokens: int = Form(default=32),
    score_threshold: float = Form(default=0.55),
    max_regions: int = Form(default=6),
    cross_class_nms_iou: float = Form(default=0.65),
    min_box_area_ratio: float = Form(default=0.003),
    padding_ratio: float = Form(default=0.15),
    batched_regions: bool = Form(default=True),
    score_with_clip: bool = Form(default=True),
    clip_relabel: bool = Form(default=True),
) -> JSONResponse:
    if precision not in ("fp16", "fp32"):
        raise HTTPException(status_code=400, detail="precision must be 'fp16' or 'fp32'")
    model_id = _resolve_model_id(model)

    with STATE.lock:
        image, source_label, human_refs = _resolve_input_image(file, image_url, sample_index)

        captioner = STATE.get_captioner(model_id, precision)
        captioner.config.num_beams = max(1, min(8, int(num_beams)))
        captioner.config.repetition_penalty = float(repetition_penalty)
        captioner.config.max_new_tokens = max(8, min(64, int(max_new_tokens)))
        captioner.config.batched_regions = bool(batched_regions)

        detector = STATE.get_detector(precision)
        detector.config.score_threshold = float(score_threshold)
        detector.config.max_regions = max(0, min(15, int(max_regions)))
        detector.config.cross_class_nms_iou = float(cross_class_nms_iou)
        detector.config.min_box_area_ratio = max(0.0, min(0.05, float(min_box_area_ratio)))
        detector.config.padding_ratio = float(padding_ratio)
        detector.config.clip_relabel = bool(clip_relabel)

        pipe_cfg = PipelineConfig(
            device=str(STATE.device),
            captioner=captioner.config,
            detector=detector.config,
        )
        pipeline = SceneUnderstandingPipeline(
            config=pipe_cfg, captioner=captioner, detector=detector
        )
        if score_with_clip or clip_relabel:
            pipeline._clip_evaluator = STATE.get_clip_evaluator()
        if clip_relabel:
            pipeline._label_refiner = STATE.get_label_refiner()

        result, orig_img = pipeline.analyze(
            image,
            score_with_clip=score_with_clip,
            batched_regions=batched_regions,
            num_beams=captioner.config.num_beams,
            padding_ratio=detector.config.padding_ratio,
            clip_relabel=bool(clip_relabel),
        )
        result.source = source_label

        # Prepare padded crop thumbnails so the UI can inspect each region visually
        region_dicts = []
        for r in result.regions:
            crop, _ = crop_region(orig_img, r.box, padding_ratio=detector.config.padding_ratio)
            d = r.to_dict()
            d["crop_thumbnail"] = _pil_to_data_url(_make_thumb(crop, 180), fmt="JPEG", quality=85)
            region_dicts.append(d)

        # Also render high-resolution downloadable side-by-side PNG
        rendered = render_scene_annotation(orig_img, result)
        payload = result.to_dict()
        payload["regions"] = region_dicts
        payload["model_label"] = MODEL_ID_TO_ENTRY.get(model_id, {}).get("label", Path(model_id).name)
        payload["human_references"] = human_refs
        payload["original_image"] = _pil_to_data_url(orig_img, fmt="JPEG", quality=90)
        payload["annotated_png"] = _pil_to_data_url(rendered, fmt="PNG")
        payload["settings"] = {
            "precision": precision,
            "num_beams": captioner.config.num_beams,
            "repetition_penalty": captioner.config.repetition_penalty,
            "score_threshold": detector.config.score_threshold,
            "max_regions": detector.config.max_regions,
            "cross_class_nms_iou": detector.config.cross_class_nms_iou,
            "padding_ratio": detector.config.padding_ratio,
            "batched_regions": bool(batched_regions),
            "score_with_clip": bool(score_with_clip),
        }
    return JSONResponse(payload)


@app.post("/api/compare")
def compare_models(
    file: UploadFile | None = File(default=None),
    image_url: str | None = Form(default=None),
    sample_index: int | None = Form(default=None),
    models: str = Form(default="vit-gpt2-zeroshot,vit-gpt2-finetuned,blip-large-zeroshot"),
    precision: str = Form(default="fp16"),
    num_beams: int = Form(default=3),
    repetition_penalty: float = Form(default=1.2),
    score_threshold: float = Form(default=0.55),
    max_regions: int = Form(default=5),
    padding_ratio: float = Form(default=0.15),
) -> JSONResponse:
    model_keys = [m.strip() for m in models.split(",") if m.strip()]
    if not model_keys:
        raise HTTPException(status_code=400, detail="Select at least one model to compare.")
    if precision not in ("fp16", "fp32"):
        raise HTTPException(status_code=400, detail="precision must be 'fp16' or 'fp32'")

    with STATE.lock:
        image, source_label, human_refs = _resolve_input_image(file, image_url, sample_index)
        detector = STATE.get_detector(precision)
        detector.config.score_threshold = float(score_threshold)
        detector.config.max_regions = max(0, min(10, int(max_regions)))
        detector.config.padding_ratio = float(padding_ratio)
        detections = detector.detect(image)
        crops = detector.crop_detections(image, detections, padding_ratio=float(padding_ratio))
        clip_eval = STATE.get_clip_evaluator()

        comparisons = []
        for mk in model_keys:
            model_id = _resolve_model_id(mk)
            captioner = STATE.get_captioner(model_id, precision)
            captioner.config.num_beams = max(1, min(8, int(num_beams)))
            captioner.config.repetition_penalty = float(repetition_penalty)
            captioner.config.batched_regions = True

            pipe_cfg = PipelineConfig(
                device=str(STATE.device),
                captioner=captioner.config,
                detector=detector.config,
            )
            pipeline = SceneUnderstandingPipeline(
                config=pipe_cfg, captioner=captioner, detector=detector
            )
            pipeline._clip_evaluator = clip_eval
            res, _ = pipeline.analyze(
                image,
                score_with_clip=True,
                batched_regions=True,
                num_beams=captioner.config.num_beams,
                padding_ratio=float(padding_ratio),
            )
            entry = MODEL_ID_TO_ENTRY.get(model_id, {})
            comparisons.append(
                {
                    "model_key": entry.get("key", mk),
                    "model_label": entry.get("label", Path(model_id).name),
                    "badge": entry.get("badge", ""),
                    "global_caption": res.global_caption,
                    "global_clip_score": res.global_clip_score,
                    "regions": [r.to_dict() for r in res.regions],
                    "timings_ms": {k: round(v, 2) for k, v in res.timings_ms.items()},
                    "peak_vram_mb": round(res.peak_vram_mb, 1),
                }
            )

        det_summary = [
            {
                "region_id": i + 1,
                "label": d.label,
                "score": round(d.score, 4),
                "box": list(d.box),
                "crop_thumbnail": _pil_to_data_url(_make_thumb(c, 150), fmt="JPEG", quality=82),
            }
            for i, (d, c) in enumerate(zip(detections, crops))
        ]

    return JSONResponse(
        {
            "source": source_label,
            "image_size": {"width": image.width, "height": image.height},
            "original_image": _pil_to_data_url(image, fmt="JPEG", quality=90),
            "human_references": human_refs,
            "detections": det_summary,
            "comparisons": comparisons,
        }
    )


@app.get("/api/benchmarks")
def get_benchmarks() -> JSONResponse:
    summary_path = METRICS_DIR / "benchmark_summary.json"
    history_path = METRICS_DIR / "training_history.json"
    manifest_path = METRICS_DIR / "dataset_manifest.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None

    fig_order = [
        ("model_comparison.png", "Global Captioning Benchmarks (Flickr8k n=1,000)"),
        ("finetuning_methods_comparison.png", "Fine-Tuning Study: Full FT vs. LoRA vs. QLoRA (4-bit NF4)"),
        ("precision_latency_vram.png", "FP32 vs. FP16 Precision Efficiency"),
        ("decoding_ablation.png", "Decoding Strategy: Greedy vs. Beam Search"),
        ("region_batching_speedup.png", "Dense Region Batching Speedup"),
        ("padding_ablation.png", "Spatial Padding δ Ablation (Granularity vs. Context)"),
        ("training_curves.png", "ViT-GPT2 Fine-Tuning Progression"),
        ("qualitative_grid.png", "Qualitative Annotated Showcase Grid"),
    ]
    figures = [
        {"filename": fn, "title": title, "url": f"/figures/{fn}"}
        for fn, title in fig_order
        if (FIGURES_DIR / fn).exists()
    ]
    return JSONResponse(
        {
            "summary": summary,
            "training_history": history,
            "dataset_manifest": manifest,
            "figures": figures,
        }
    )


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"Starting Multimodal Scene Understanding Studio at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
