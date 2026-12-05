# Extrator tradicional (PDI) — parte do Thiago de Lima

from __future__ import annotations

from app.core.exceptions import ComponentNotImplementedError
from app.core.interfaces.extractor import ApproachType, BaseFeatureExtractor, ExtractionResult


class TraditionalFeatureExtractor(BaseFeatureExtractor):
    """Thiago: segmentação -> representação/descrição -> vetor 1D float32 (mudar is_implemented=True)."""

    @property
    def approach(self) -> ApproachType:
        return ApproachType.TRADITIONAL

    @property
    def name(self) -> str:
        return "Traditional-PDI-Extractor (Aguardando Thiago de Lima)"

    @property
    def dimension(self) -> int:
        return 0

    @property
    def is_implemented(self) -> bool:
        return False

    def extract(self, image_bytes: bytes) -> ExtractionResult:
        raise ComponentNotImplementedError(
            "O extrator tradicional de PDI ainda não foi implementado por Thiago de Lima.",
            details={
                "component": "extractor_traditional",
                "owner": "Thiago de Lima (Engenheiro de PDI)",
                "file": "backend/app/modules/extraction/traditional.py",
                "requirements": ["RF09", "RN03", "RN04", "RN06", "RN07"],
            },
        )
