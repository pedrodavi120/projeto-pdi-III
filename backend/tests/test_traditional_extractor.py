# Testes unitários do extrator tradicional de PDI (Thiago de Lima)

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from app.core.interfaces.extractor import ApproachType
from app.modules.extraction.traditional import TraditionalFeatureExtractor


def _make_leaf_like_png(size: tuple[int, int] = (200, 200), angle: float = 0.0) -> bytes:
    """Cria imagem sintética de uma elipse verde sobre fundo claro para testar segmentação."""
    img = Image.new("RGB", size, (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse((60, 30, 140, 170), fill=(40, 140, 50))
    if angle != 0.0:
        img = img.rotate(angle, fillcolor=(240, 240, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_traditional_extractor_contract() -> None:
    extractor = TraditionalFeatureExtractor()
    assert extractor.approach == ApproachType.TRADITIONAL
    assert extractor.is_implemented is True
    assert extractor.dimension == 35

    result = extractor.extract(_make_leaf_like_png())
    assert result.vector.shape == (35,)
    assert result.vector.dtype == np.float32
    assert np.all(np.isfinite(result.vector))
    assert np.isclose(np.linalg.norm(result.vector), 1.0, atol=1e-4)


def test_traditional_extractor_handles_uniform_image() -> None:
    img = Image.new("RGB", (64, 64), (120, 120, 120))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    extractor = TraditionalFeatureExtractor()
    result = extractor.extract(buf.getvalue())
    assert result.vector.shape == (35,)
    assert np.all(np.isfinite(result.vector))
