# Extrator profundo (DINOv2 pré-treinado) — Thiago de Lima (Engenheiro de PDI)

from __future__ import annotations

import io
import time

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from app.core.interfaces.extractor import ApproachType, BaseFeatureExtractor, ExtractionResult


class DinoV2FeatureExtractor(BaseFeatureExtractor):
    """Extrator profundo com DINOv2 pré-treinado (dinov2_vits14, 384 dimensões, sem ajuste fino)."""

    _MODEL_NAME = "dinov2_vits14"
    _DIMENSION = 384

    def __init__(self, device: str | None = None) -> None:
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model: torch.nn.Module | None = None
        self._transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    @property
    def approach(self) -> ApproachType:
        return ApproachType.DEEP

    @property
    def name(self) -> str:
        return f"DINOv2 ({self._MODEL_NAME})"

    @property
    def dimension(self) -> int:
        return self._DIMENSION

    @property
    def is_implemented(self) -> bool:
        return True

    def _get_model(self) -> torch.nn.Module:
        """Carrega o modelo DINOv2 pré-treinado sob demanda e o mantém em modo de avaliação."""
        if self._model is None:
            model = torch.hub.load(
                "facebookresearch/dinov2",
                self._MODEL_NAME,
                trust_repo=True,
            )
            model.eval()
            model.to(self._device)
            self._model = model
        return self._model

    def extract(self, image_bytes: bytes) -> ExtractionResult:
        start = time.perf_counter()

        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")

        tensor = self._transform(rgb).unsqueeze(0).to(self._device)
        model = self._get_model()

        with torch.no_grad():
            embedding = model(tensor).squeeze(0).detach().cpu().numpy().astype(np.float32)

        # Normalização L2 para compatibilidade com busca por similaridade no FAISS (RN06)
        norm = float(np.linalg.norm(embedding))
        if norm > 1e-12:
            embedding = embedding / norm

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ExtractionResult(
            vector=embedding,
            extraction_time_ms=elapsed_ms,
            metadata={
                "extractor": self.name,
                "dimension": self.dimension,
                "device": self._device,
            },
        )
