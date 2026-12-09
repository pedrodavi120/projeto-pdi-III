# Extrator tradicional (PDI) — Thiago de Lima (Engenheiro de PDI)
# Pipeline clássico: Pré-processamento -> Segmentação (Otsu + Morfologia) -> Representação e Descrição

from __future__ import annotations

import io
import time

import cv2
import numpy as np
from PIL import Image

from app.core.interfaces.extractor import ApproachType, BaseFeatureExtractor, ExtractionResult


class TraditionalFeatureExtractor(BaseFeatureExtractor):
    """Extrator tradicional de PDI: segmentação por Otsu + morfologia e descritores de forma, cor e textura."""

    _SHAPE_DIM = 9    # 7 Momentos de Hu + circularidade + razão de aspecto
    _COLOR_BINS = 8   # 8 bins por canal (H, S, V) = 24 valores
    _TEXTURE_DIM = 2  # média e desvio padrão dos níveis de cinza dentro da máscara

    @property
    def approach(self) -> ApproachType:
        return ApproachType.TRADITIONAL

    @property
    def name(self) -> str:
        return "Traditional-PDI (Otsu + Morfologia + Hu/HSV/Cinza)"

    @property
    def dimension(self) -> int:
        return self._SHAPE_DIM + (self._COLOR_BINS * 3) + self._TEXTURE_DIM

    @property
    def is_implemented(self) -> bool:
        return True

    def extract(self, image_bytes: bytes) -> ExtractionResult:
        start = time.perf_counter()

        rgb = self._decode_rgb(image_bytes)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        # 1. Segmentação: suavização Gaussiana + limiarização de Otsu + morfologia
        mask, contour = self._segment_object(gray)

        # 2. Representação e Descrição alimentadas pela segmentação (RN04)
        shape_feats = self._extract_shape_descriptors(contour, mask)
        color_feats = self._extract_color_histogram(rgb, mask)
        texture_feats = self._extract_texture_descriptors(gray, mask)

        # 3. Concatenação e normalização L2 para compatibilidade com FAISS (RN06)
        vector = np.concatenate([shape_feats, color_feats, texture_feats]).astype(np.float32)
        norm = float(np.linalg.norm(vector))
        if norm > 1e-12:
            vector = vector / norm

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        foreground_ratio = float(np.count_nonzero(mask)) / float(mask.size)

        return ExtractionResult(
            vector=vector,
            extraction_time_ms=elapsed_ms,
            metadata={
                "extractor": self.name,
                "dimension": self.dimension,
                "foreground_ratio": round(foreground_ratio, 4),
            },
        )

    @staticmethod
    def _decode_rgb(image_bytes: bytes) -> np.ndarray:
        """Decodifica os bytes da imagem para um array RGB uint8."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    @staticmethod
    def _segment_object(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Segmenta o objeto principal usando Filtro Gaussiano, Otsu e Morfologia Matemática."""
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Se as bordas da imagem forem majoritariamente brancas, o fundo ficou branco; invertemos
        # para garantir objeto = 255 (branco) e fundo = 0 (preto).
        border_pixels = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
        if float(np.mean(border_pixels)) > 127.0:
            binary = cv2.bitwise_not(binary)

        # Abertura remove ruídos isolados; fechamento preenche pequenos buracos no objeto
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        # Seleciona o maior contorno conectado como objeto de interesse
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            fallback_mask = np.full(gray.shape, 255, dtype=np.uint8)
            return fallback_mask, None

        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) < 10.0:
            fallback_mask = np.full(gray.shape, 255, dtype=np.uint8)
            return fallback_mask, None

        object_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(object_mask, [largest_contour], contourIdx=-1, color=255, thickness=-1)
        return object_mask, largest_contour

    def _extract_shape_descriptors(
        self,
        contour: np.ndarray | None,
        mask: np.ndarray,
    ) -> np.ndarray:
        """Calcula 7 Momentos de Hu + circularidade e razão de aspecto."""
        if contour is None:
            return np.zeros(self._SHAPE_DIM, dtype=np.float32)

        moments = cv2.moments(mask, binaryImage=True)
        hu = cv2.HuMoments(moments).flatten()
        # Escala logarítmica clássica para estabilizar a magnitude dos Momentos de Hu
        hu_log = np.sign(hu) * np.log10(np.abs(hu) + 1e-12) * -1.0

        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, closed=True))
        circularity = (4.0 * np.pi * area) / (perimeter * perimeter) if perimeter > 1e-6 else 0.0

        _, _, width, height = cv2.boundingRect(contour)
        aspect_ratio = float(width) / float(height) if height > 0 else 0.0

        geom = np.array([circularity, aspect_ratio], dtype=np.float32)
        return np.concatenate([hu_log.astype(np.float32), geom])

    def _extract_color_histogram(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Calcula histograma HSV normalizado apenas dentro da máscara segmentada."""
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        ranges = [(0, 180), (0, 256), (0, 256)]
        histograms: list[np.ndarray] = []

        for channel_idx, (low, high) in enumerate(ranges):
            hist = cv2.calcHist([hsv], [channel_idx], mask, [self._COLOR_BINS], [low, high]).flatten()
            total = float(hist.sum())
            if total > 0.0:
                hist = hist / total
            histograms.append(hist.astype(np.float32))

        return np.concatenate(histograms)

    @staticmethod
    def _extract_texture_descriptors(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Média e desvio padrão normalizados dos níveis de cinza dentro da máscara."""
        pixels = gray[mask > 0]
        if pixels.size == 0:
            return np.zeros(2, dtype=np.float32)

        norm_pixels = pixels.astype(np.float32) / 255.0
        mean_val = float(np.mean(norm_pixels))
        std_val = float(np.std(norm_pixels))

        return np.array([mean_val, std_val], dtype=np.float32)
