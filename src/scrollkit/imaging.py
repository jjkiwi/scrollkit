"""Image encoding helpers."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image


def encode_webp(a: np.ndarray, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a)).save(buf, format="WEBP", quality=quality, method=2)
    return buf.getvalue()


def encode_png_rgba(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a), mode="RGBA").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()
