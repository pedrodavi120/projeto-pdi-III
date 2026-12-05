# Guia de Integração — Engenheiro de Recuperação de Informação (Cleiton Mizael)

Este diretório contém o adaptador FAISS usado pelo servidor para indexação e busca por similaridade em ambas as abordagens (`traditional` e `deep`).

## O que você precisa implementar

Arquivo: `backend/app/modules/retrieval/faiss_index.py` (`FaissVectorIndex(BaseVectorIndex)`).

- Requisitos: **RF05, RF06, RN02, RN06**
- Métodos obrigatórios:
  - `add(image_ids, vectors)`: recebe `image_ids: list[str]` e `vectors: np.ndarray` de shape `(N, D)` em `float32`.
  - `search(query_vector, top_k)`: recebe vetor 1D `float32` e retorna até `min(top_k, size())` objetos `IndexMatch(image_id, score, distance, rank)`, ordenados do maior `score` (mais similar) para o menor, com `rank` começando em `1`.
  - `save(path)` e `load(path)`: persiste e recarrega o índice FAISS (`path` em `data/indices/<approach>.faiss`) juntamente com o mapeamento `faiss_idx -> image_id` (ex.: `path.with_suffix('.meta.json')`).
  - `size()`: retorna o total de vetores atualmente no índice.
  - `reset(dimension)`: reinicia o índice para uma nova indexação completa da coleção.
- Alterar `is_implemented` para `True`.
- Caso adicione `faiss-cpu`, documente-a em `backend/requirements-ir.txt`.
