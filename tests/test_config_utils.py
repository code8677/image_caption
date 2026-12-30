"""Unit tests for config YAML roundtrip, seeding, and annotation rendering."""

from pathlib import Path

from PIL import Image

from scene_understanding.captioner import clean_caption
from scene_understanding.config import PipelineConfig
from scene_understanding.pipeline import RegionCaption, SceneResult
from scene_understanding.utils import set_seed
from scene_understanding.visualize import render_scene_annotation


def test_config_yaml_roundtrip(tmp_path: Path):
    cfg = PipelineConfig()
    cfg.captioner.num_beams = 5
    cfg.detector.padding_ratio = 0.20
    yaml_path = tmp_path / "cfg.yaml"
    cfg.save_yaml(yaml_path)

    loaded = PipelineConfig.from_yaml(yaml_path)
    assert loaded.captioner.num_beams == 5
    assert loaded.detector.padding_ratio == 0.20
    assert loaded.seed == cfg.seed


def test_set_seed_reproducibility():
    import random

    import numpy as np
    import torch

    set_seed(123)
    a = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    set_seed(123)
    b = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert a == b


def test_clean_caption():
    assert clean_caption("  a   dog  running \n ") == "a dog running"
    assert clean_caption(". a cat sleeps") == "a cat sleeps"
    assert clean_caption("A brown dog is playing in the snow .") == "A brown dog is playing in the snow."
    assert clean_caption("It 's a dog , running !") == "It's a dog, running!"


def test_render_scene_annotation_creates_image(tmp_path: Path):
    img = Image.new("RGB", (640, 480), color=(210, 225, 240))
    res = SceneResult(
        source="synthetic.png",
        image_size=(640, 480),
        global_caption="a golden retriever running across a grassy park near trees",
        regions=[
            RegionCaption(
                region_id=1,
                box=(80, 120, 320, 400),
                padded_box=(44, 78, 356, 442),
                label="dog",
                score=0.97,
                caption="a brown dog leaping mid-air over green grass",
                clip_score=0.812,
            ),
            RegionCaption(
                region_id=2,
                box=(390, 140, 470, 210),
                padded_box=(378, 130, 482, 220),
                label="frisbee",
                score=0.88,
                caption="a red frisbee flying in motion",
                clip_score=0.774,
            ),
        ],
        timings_ms={"global_caption": 42.1, "detection": 28.4, "region_caption": 51.3, "total": 121.8},
        peak_vram_mb=1850.0,
        model_name="nlpconnect/vit-gpt2-image-captioning",
        precision="fp16",
        num_beams=3,
        global_clip_score=0.835,
    )
    out_path = tmp_path / "annotated.png"
    rendered = render_scene_annotation(img, res, output_path=out_path)
    assert out_path.exists()
    assert rendered.width > img.width
    assert res.to_dict()["num_regions"] == 2
    assert "a golden retriever" in res.format_text_report()


def test_url_image_helpers():
    import base64
    import io

    from scene_understanding.utils import (
        _extract_og_image_url,
        _unwrap_google_image_url,
        load_image,
    )

    g_url = "https://www.google.com/imgres?imgurl=https%3A%2F%2Fexample.com%2Fdog.jpg&imgrefurl=https%3A%2F%2Fexample.com"
    assert _unwrap_google_image_url(g_url) == "https://example.com/dog.jpg"
    b_url = "https://www.bing.com/images/search?view=detailV2&ccid=abc&mediaurl=https%3A%2F%2Fexample.com%2Fbird.png&thid=123"
    assert _unwrap_google_image_url(b_url) == "https://example.com/bird.png"
    assert _unwrap_google_image_url("https://example.com/cat.png") == "https://example.com/cat.png"

    html = '<html><head><meta property="og:image" content="https://cdn.example.com/pic.jpg?a=1&amp;b=2"></head></html>'
    assert _extract_og_image_url(html, "https://example.com/page") == "https://cdn.example.com/pic.jpg?a=1&b=2"

    html_rev = '<meta content="/assets/hero.png" property="og:image" />'
    assert _extract_og_image_url(html_rev, "https://example.com/post/1") == "https://example.com/assets/hero.png"

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    loaded = load_image(data_uri)
    assert loaded.size == (8, 8)
