"""Shared utilities: seeding, device selection, VRAM tracking, and image loading."""

from __future__ import annotations

import base64
import html as html_lib
import io
import os
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from urllib.parse import parse_qs, urljoin, urlparse

import numpy as np
import requests
import torch
from PIL import Image, ImageOps


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve requested device string to a concrete torch.device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return resolved


def get_device_info(device: torch.device) -> dict[str, object]:
    """Return human-readable compute device metadata."""
    info: dict[str, object] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["vram_total_mb"] = round(props.total_memory / (1024**2), 1)
    return info


def reset_peak_memory(device: torch.device) -> None:
    """Reset CUDA peak memory counters safely."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_memory_mb(device: torch.device) -> float:
    """Return peak allocated GPU memory in MiB (0.0 on CPU)."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        return torch.cuda.max_memory_allocated(device) / (1024**2)
    return 0.0


def get_allocated_memory_mb(device: torch.device) -> float:
    """Return currently allocated GPU memory in MiB (0.0 on CPU)."""
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.memory_allocated(device) / (1024**2)
    return 0.0


@contextmanager
def cuda_timer(device: torch.device) -> Iterator[dict[str, float]]:
    """Wall-clock timer with CUDA synchronization for accurate GPU latency measurement."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    result = {"ms": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        result["ms"] = (time.perf_counter() - start) * 1000.0


_META_IMG_RE = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:og:image|twitter:image|og:image:secure_url)["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_META_IMG_REV_RE = re.compile(
    r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:og:image|twitter:image|og:image:secure_url)["\']',
    re.IGNORECASE,
)

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _unwrap_google_image_url(url: str) -> str:
    """Extract the direct target image URL from search-engine image viewer links.

    Supports Google Images (imgurl), Bing Images (mediaurl), Yahoo Images (imgurl),
    Yandex Images (img_url), and DuckDuckGo (iai).
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    qs = parse_qs(parsed.query)

    if "google." in host and parsed.path == "/imgres" and qs.get("imgurl"):
        return qs["imgurl"][0]
    if "bing." in host and "/images/" in parsed.path:
        for param in ("mediaurl", "imgurl"):
            if qs.get(param):
                return qs[param][0]
        # Bing detailV2 links often omit mediaurl but include thid=OIP.xxx (public thumbnail)
        if qs.get("thid"):
            thid = qs["thid"][0]
            return f"https://tse1.mm.bing.net/th?id={thid}&pid=Api"
        # Avoid silently falling back to Bing's generic logo og:image banner
        raise ValueError(
            "That is a Bing Images search page URL without a direct image link ('mediaurl' or 'thid'). "
            "Right-click the actual photo and select 'Copy image address' (or save and upload it)."
        )
    if ("yahoo." in host or "yandex." in host or "duckduckgo." in host):
        for param in ("imgurl", "img_url", "iai"):
            if qs.get(param):
                return qs[param][0]
    return url


def _extract_og_image_url(html_text: str, base_url: str) -> str | None:
    """Find og:image / twitter:image URL inside an HTML page."""
    match = _META_IMG_RE.search(html_text) or _META_IMG_REV_RE.search(html_text)
    if not match:
        return None
    raw_url = html_lib.unescape(match.group(1).strip())
    if not raw_url:
        return None
    return urljoin(base_url, raw_url)


def _decode_data_url(data_url: str) -> Image.Image:
    """Decode a base64 data:image/... URI into a PIL Image."""
    if "," not in data_url:
        raise ValueError("Invalid data:image URL format.")
    _, encoded = data_url.split(",", 1)
    raw = base64.b64decode(encoded)
    return Image.open(io.BytesIO(raw))


def _fetch_image_from_url(url: str, timeout: int = 20, _depth: int = 0) -> Image.Image:
    """Download an image from a direct URL, handling Google links, 403 Referer retry, and HTML og:image pages."""
    clean_url = url.strip()
    if clean_url.startswith("blob:"):
        raise ValueError(
            "Browser 'blob:' URLs only exist inside your browser tab and cannot be downloaded by the server. "
            "Please save the image and upload it instead."
        )
    if clean_url.startswith("data:image/"):
        return _decode_data_url(clean_url)

    target_url = _unwrap_google_image_url(clean_url)
    parsed_orig = urlparse(clean_url)
    qs_orig = parse_qs(parsed_orig.query)
    fallback_thid_url = (
        f"https://tse1.mm.bing.net/th?id={qs_orig['thid'][0]}&pid=Api"
        if ("bing." in parsed_orig.netloc.lower() and qs_orig.get("thid"))
        else None
    )

    def _get(u: str) -> requests.Response:
        r = requests.get(u, timeout=timeout, headers=_BROWSER_HEADERS, allow_redirects=True)
        if r.status_code == 403:
            p = urlparse(u)
            rh = dict(_BROWSER_HEADERS)
            rh["Referer"] = f"{p.scheme}://{p.netloc}/"
            r = requests.get(u, timeout=timeout, headers=rh, allow_redirects=True)
        return r

    try:
        resp = _get(target_url)
        if resp.status_code >= 400 and fallback_thid_url and target_url != fallback_thid_url:
            resp = _get(fallback_thid_url)
    except Exception:
        if fallback_thid_url and target_url != fallback_thid_url:
            resp = _get(fallback_thid_url)
        else:
            raise

    if resp.status_code == 403:
        raise ValueError(
            "That website blocked automated image download (HTTP 403 Forbidden). "
            "Right-click the image → 'Save image as…' and upload it directly."
        )
    resp.raise_for_status()

    content_type = (resp.headers.get("Content-Type") or "").lower().split(";")[0].strip()

    # Try opening directly as image bytes first
    try:
        img = Image.open(io.BytesIO(resp.content))
        img.load()
        return img
    except Exception:
        pass

    # If the URL returned an HTML webpage (e.g., Unsplash/Pexels/news page), try og:image once
    if _depth == 0 and ("html" in content_type or resp.content.lstrip()[:15].lower().startswith((b"<!doctype", b"<html"))):
        html_text = resp.text
        og_url = _extract_og_image_url(html_text, resp.url)
        if og_url and og_url != target_url:
            return _fetch_image_from_url(og_url, timeout=timeout, _depth=1)
        raise ValueError(
            "That URL returned a webpage (HTML), not a direct image file. "
            "Right-click the image on that page and select 'Copy image address', or upload the image directly."
        )

    if content_type == "image/svg+xml":
        raise ValueError(
            "SVG vector images are not supported. Please provide a JPG, PNG, WebP, or AVIF image."
        )

    ct_label = f" ({content_type})" if content_type else ""
    raise ValueError(
        f"The URL did not return a readable image file{ct_label}. "
        "Please paste a direct image URL (.jpg, .png, .webp) or upload the image file."
    )


def load_image(source: str | Path | Image.Image, timeout: int = 20) -> Image.Image:
    """Load an RGB PIL image from a local path, HTTP(S) / data:image URL, or existing PIL Image."""
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")

    src_str = str(source).strip()
    if src_str.startswith(("http://", "https://", "data:image/")):
        img = _fetch_image_from_url(src_str, timeout=timeout)
    else:
        path = Path(src_str)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        img = Image.open(path)

    return ImageOps.exif_transpose(img).convert("RGB")
