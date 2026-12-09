# Testes unitários do extrator profundo DINOv2 (Thiago de Lima)

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from app.core.interfaces.extractor import ApproachType
from app.modules.extraction.deep_dinov2 import DinoV2FeatureExtractor


def _make_sample_png() -> bytes:
    img = Image.new("RGB", (256, 256), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse((70, 40, 180, 210), fill=(40, 140, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_dinov2_extractor_contract() -> None:
    extractor = DinoV2FeatureExtractor()
    assert extractor.approach == ApproachType.DEEP
    assert extractor.is_implemented is True
    assert extractor.dimension == 384

    result = extractor.extract(_make_sample_png())
    assert result.vector.shape == (384,)
    assert result.vector.dtype == np.float32
    assert np.all(np.isfinite(result.vector))
    assert np.isclose(np.linalg.norm(result.vector), 1.0, atol=1e-4)
