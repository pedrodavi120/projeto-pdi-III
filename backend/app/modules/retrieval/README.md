# Módulo de Recuperação de Informação — FAISS (Cleiton Mizael)

Este diretório contém o adaptador FAISS (`FaissVectorIndex`) utilizado pelo servidor para indexação vetorial e busca por similaridade em ambas as abordagens (`traditional` — 35D e `deep` — 384D).

## Implementação (`backend/app/modules/retrieval/faiss_index.py`)

- **Requisitos atendidos:** `RF05`, `RF06`, `RN02`, `RN06`
- **Contrato implementado:** `BaseVectorIndex` (`backend/app/core/interfaces/vector_index.py`)
- **Métricas suportadas:**
  - `cosine` (padrão em produção): normalização L2 em cópia contígua + `METRIC_INNER_PRODUCT` (`score ∈ [-1, 1]`, `distance = 1 - score`).
  - `l2`: `METRIC_L2` com conversão para distância Euclidiana real e `score = 1 / (1 + distance)`.
- **Estruturas FAISS suportadas:**
  - `flat` (padrão em produção): `IndexFlatIP` / `IndexFlatL2` (busca exata).
  - `ivf_flat`: `IndexIVFFlat` (configurável por `nlist` e `nprobe`).
  - `hnsw`: `IndexHNSWFlat` (configurável por `hnsw_m`, `ef_construction` e `ef_search`).
- **Persistência:** grava o índice binário em `data/indices/<approach>.faiss` acompanhado de `data/indices/<approach>.meta.json` com dimensão, métrica, parâmetros e mapeamento posicional `faiss_idx -> image_id`.
- **Dependências:** listadas em `backend/requirements-ir.txt` (`faiss-cpu`, `matplotlib`).
