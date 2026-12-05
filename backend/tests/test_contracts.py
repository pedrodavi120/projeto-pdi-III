# Testes dos contratos vetoriais (RN06, RN07)

from __future__ import annotations

import numpy as np
import pytest

from app.core.interfaces.extractor import ExtractionResult


def test_extraction_result_converts_to_contiguous_float32() -> None:
    raw = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    result = ExtractionResult(vector=raw, extraction_time_ms=1.25)
    assert result.vector.dtype == np.float32
    assert result.vector.shape == (3,)
    assert result.vector.flags["C_CONTIGUOUS"]


def test_extraction_result_rejects_non_1d_vector() -> None:
    with pytest.raises(ValueError, match="1D"):
        ExtractionResult(vector=np.zeros((2, 3), dtype=np.float32), extraction_time_ms=0.1)


def test_extraction_result_rejects_empty_vector() -> None:
    with pytest.raises(ValueError, match="vazio"):
        ExtractionResult(vector=np.array([], dtype=np.float32), extraction_time_ms=0.1)


def test_extraction_result_rejects_nan_or_inf() -> None:
    with pytest.raises(ValueError, match="inválidos"):
        ExtractionResult(vector=np.array([1.0, np.nan], dtype=np.float32), extraction_time_ms=0.1)

    with pytest.raises(ValueError, match="inválidos"):
        ExtractionResult(vector=np.array([1.0, np.inf], dtype=np.float32), extraction_time_ms=0.1)
