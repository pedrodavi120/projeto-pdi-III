# Extrator profundo (DINOv2) — parte do Thiago de Lima

from __future__ import annotations

from app.core.exceptions import ComponentNotImplementedError
from app.core.interfaces.extractor import ApproachType, BaseFeatureExtractor, ExtractionResult


class DinoV2FeatureExtractor(BaseFeatureExtractor):
    """Thiago: carregar DINOv2 pré-treinado e retornar embedding 1D float32 (mudar is_implemented=True)."""

    @property
    def approach(self) -> ApproachType:
        return ApproachType.DEEP

    @property
    def name(self) -> str:
        return "DINOv2-Extractor (Aguardando Thiago de Lima)"

    @property
    def dimension(self) -> int:
        return 0

    @property
    def is_implemented(self) -> bool:
        return False

    def extract(self, image_bytes: bytes) -> ExtractionResult:
        raise ComponentNotImplementedError(
            "O extrator profundo DINOv2 ainda não foi implementado por Thiago de Lima.",
            details={
                "component": "extractor_deep",
                "owner": "Thiago de Lima (Engenheiro de PDI)",
                "file": "backend/app/modules/extraction/deep_dinov2.py",
                "requirements": ["RN05", "RN06", "RN07"],
            },
        )
