# Guia de Integração — Engenheiro de PDI (Thiago de Lima)

Este diretório concentra os extratores de características visuais que se conectam automaticamente ao servidor FastAPI definido em `backend/app/core/container.py`.

## O que você precisa implementar

1. **`traditional.py` — `TraditionalFeatureExtractor(BaseFeatureExtractor)`**
   - Requisitos: **RF09, RN03, RN04, RN06, RN07**
   - Pipeline obrigatório:
     - Segmentação dos objetos/regiões de interesse a partir dos `image_bytes`.
     - Representação e descrição alimentadas pelos resultados da segmentação.
     - Geração de vetor numérico 1D `np.float32` com comprimento fixo (`dimension > 0`).
   - Alterar `is_implemented` para `True` e `dimension` para a dimensionalidade exata do descritor.

2. **`deep_dinov2.py` — `DinoV2FeatureExtractor(BaseFeatureExtractor)`**
   - Requisitos: **RN05, RN06, RN07**
   - Utilizar DINOv2 pré-treinado (sem necessidade de treinamento/ajuste fino).
   - Retornar embedding 1D `np.float32` com comprimento fixo (`dimension > 0`, ex.: 384 para `dinov2_vits14` ou 768 para `dinov2_vitb14`).
   - Alterar `is_implemented` para `True`.

## Regras do Contrato (`ExtractionResult`)

- Retornar `ExtractionResult(vector=..., extraction_time_ms=..., metadata={...})`.
- `vector` deve ser `np.ndarray` 1D, `dtype=np.float32`, sem `NaN` ou `Inf`.
- O mesmo método `extract(image_bytes)` é chamado tanto na **indexação** quanto na **consulta**, garantindo o requisito **RN07**.
- Caso adicione dependências como `opencv-python`, `scikit-image`, `torch` ou `torchvision`, documente-as em `backend/requirements-pdi.txt`.
