"""Interactive Streamlit demo for Multimodal Scene Understanding."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from scene_understanding.config import CaptionConfig, DetectorConfig, PipelineConfig
from scene_understanding.pipeline import SceneUnderstandingPipeline
from scene_understanding.visualize import render_scene_annotation

st.set_page_config(
    page_title="Multimodal Scene Understanding",
    page_icon="🔍",
    layout="wide",
)

st.title("Multimodal Scene Understanding")
st.caption(
    "Vision-Transformer Global Captioning + Faster R-CNN ResNet-50 FPN v2 "
    "Detection-Guided Dense Region Captioning"
)


@st.cache_resource(show_spinner="Loading vision-language models...")
def load_pipeline(model_name: str, precision: str) -> SceneUnderstandingPipeline:
    cfg = PipelineConfig(
        captioner=CaptionConfig(model_name=model_name, precision=precision),  # type: ignore[arg-type]
        detector=DetectorConfig(precision=precision),  # type: ignore[arg-type]
    )
    return SceneUnderstandingPipeline(cfg)


with st.sidebar:
    st.header("Configuration")
    model_choice = st.selectbox(
        "Captioning Backbone",
        options=[
            "Salesforce/blip-image-captioning-large",
            "checkpoints/vit-gpt2-flickr8k",
            "checkpoints/vit-gpt2-flickr8k-lora",
            "checkpoints/vit-gpt2-flickr8k-qlora",
            "nlpconnect/vit-gpt2-image-captioning",
            "Salesforce/blip-image-captioning-base",
        ],
    )
    precision = st.radio("Precision Mode", ["fp16", "fp32"], horizontal=True)
    num_beams = st.slider("Beam Width (B)", 1, 5, 3)
    score_thresh = st.slider("Detector Confidence (τ)", 0.25, 0.90, 0.55, 0.05)
    max_regions = st.slider("Max Regions (K)", 1, 10, 6)
    padding_ratio = st.slider("Spatial Padding (δ)", 0.0, 0.30, 0.15, 0.05)
    batched = st.checkbox("Batched Region Decoding", value=True)
    compute_clip = st.checkbox("Compute CLIPScore Grounding", value=True)

tab_upload, tab_url = st.tabs(["Upload Image", "Image URL"])
image_source = None
with tab_upload:
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        image_source = Image.open(uploaded).convert("RGB")
with tab_url:
    url = st.text_input("Enter an HTTP(S) image URL")
    if url.strip():
        image_source = url.strip()

if image_source is not None and st.button("Analyze Scene", type="primary"):
    pipeline = load_pipeline(model_choice, precision)
    pipeline.detector.config.score_threshold = score_thresh
    pipeline.detector.config.max_regions = max_regions
    pipeline.detector.config.padding_ratio = padding_ratio

    with st.spinner("Generating global & dense region captions..."):
        result, img = pipeline.analyze(
            image_source,
            score_with_clip=compute_clip,
            batched_regions=batched,
            num_beams=num_beams,
            padding_ratio=padding_ratio,
        )
        rendered = render_scene_annotation(img, result)

    st.image(rendered, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detected Regions", len(result.regions))
    c2.metric("Total Latency", f"{result.timings_ms.get('total', 0.0):.1f} ms")
    c3.metric("Peak VRAM", f"{result.peak_vram_mb:.0f} MiB")
    c4.metric(
        "Global CLIPScore",
        f"{result.global_clip_score:.3f}" if result.global_clip_score is not None else "N/A",
    )

    with st.expander("Structured JSON Output"):
        st.code(json.dumps(result.to_dict(), indent=2), language="json")
