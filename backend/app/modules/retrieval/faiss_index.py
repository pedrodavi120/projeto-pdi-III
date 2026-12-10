# Índice vetorial FAISS — Cleiton Mizael (Engenheiro de Recuperação de Informação)
# Requisitos atendidos: RF05, RF06, RN02, RN06

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import faiss
import numpy as np

from app.core.interfaces.extractor import ApproachType
from app.core.interfaces.vector_index import BaseVectorIndex, IndexMatch

MetricType = Literal["cosine", "l2"]
IndexType = Literal["flat", "ivf_flat", "hnsw"]

_VALID_METRICS: tuple[str, ...] = ("cosine", "l2")
_VALID_INDEX_TYPES: tuple[str, ...] = ("flat", "ivf_flat", "hnsw")


class FaissVectorIndex(BaseVectorIndex):
    """Adaptador FAISS para indexação vetorial e busca por similaridade (RF05, RF06, RN02, RN06).

    Suporta:
    - Métricas: ``cosine`` (produto interno sobre vetores L2-normalizados) e ``l2`` (Euclidiana).
    - Estruturas FAISS: ``flat`` (busca exata), ``ivf_flat`` (índice invertido) e ``hnsw`` (grafo).
    - Persistência completa em disco: arquivo binário ``.faiss`` + metadados ``.meta.json`` com
      o mapeamento posicional ``faiss_idx <-> image_id``.
    """

    def __init__(
        self,
        approach: ApproachType,
        *,
        metric: MetricType = "cosine",
        index_type: IndexType = "flat",
        nlist: int = 16,
        nprobe: int = 4,
        hnsw_m: int = 16,
        ef_construction: int = 40,
        ef_search: int = 32,
    ) -> None:
        if metric not in _VALID_METRICS:
            raise ValueError(f"Métrica inválida '{metric}'. Use uma de {_VALID_METRICS}.")
        if index_type not in _VALID_INDEX_TYPES:
            raise ValueError(
                f"Tipo de índice inválido '{index_type}'. Use um de {_VALID_INDEX_TYPES}."
            )
        if nlist < 1 or nprobe < 1:
            raise ValueError("Os parâmetros 'nlist' e 'nprobe' devem ser inteiros >= 1.")
        if hnsw_m < 2 or ef_construction < 1 or ef_search < 1:
            raise ValueError("Os parâmetros HNSW devem ser positivos (hnsw_m >= 2).")

        self._approach = approach
        self._metric: MetricType = metric
        self._index_type: IndexType = index_type
        self._nlist = int(nlist)
        self._nprobe = int(nprobe)
        self._hnsw_m = int(hnsw_m)
        self._ef_construction = int(ef_construction)
        self._ef_search = int(ef_search)

        self._dimension: int = 0
        self._index: faiss.Index | None = None
        self._id_map: list[str] = []

    @property
    def approach(self) -> ApproachType:
        return self._approach

    @property
    def name(self) -> str:
        index_labels = {
            "flat": "IndexFlatIP" if self._metric == "cosine" else "IndexFlatL2",
            "ivf_flat": f"IndexIVFFlat(nlist={self._nlist}, nprobe={self._nprobe})",
            "hnsw": f"IndexHNSWFlat(M={self._hnsw_m}, efSearch={self._ef_search})",
        }
        metric_label = "Cosseno" if self._metric == "cosine" else "Euclidiana L2"
        return f"FAISS {index_labels[self._index_type]} [{metric_label}]"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def metric(self) -> MetricType:
        return self._metric

    @property
    def index_type(self) -> IndexType:
        return self._index_type

    @property
    def is_implemented(self) -> bool:
        return True

    def _faiss_metric(self) -> int:
        return faiss.METRIC_INNER_PRODUCT if self._metric == "cosine" else faiss.METRIC_L2

    def _build_faiss_index(self, dimension: int, *, effective_nlist: int | None = None) -> faiss.Index:
        metric_id = self._faiss_metric()

        if self._index_type == "flat":
            if self._metric == "cosine":
                return faiss.IndexFlatIP(dimension)
            return faiss.IndexFlatL2(dimension)

        if self._index_type == "ivf_flat":
            nlist = max(1, int(effective_nlist if effective_nlist is not None else self._nlist))
            quantizer = (
                faiss.IndexFlatIP(dimension)
                if self._metric == "cosine"
                else faiss.IndexFlatL2(dimension)
            )
            index = faiss.IndexIVFFlat(quantizer, dimension, nlist, metric_id)
            index.nprobe = min(self._nprobe, nlist)
            return index

        # HNSW
        index = faiss.IndexHNSWFlat(dimension, self._hnsw_m, metric_id)
        index.hnsw.efConstruction = self._ef_construction
        index.hnsw.efSearch = self._ef_search
        return index

    def _prepare_matrix(self, vectors: np.ndarray) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"A matriz de vetores deve ser 2D (N, D); recebido ndim={arr.ndim}.")
        if arr.shape[1] <= 0:
            raise ValueError("A dimensão dos vetores deve ser maior que zero.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("A matriz de vetores contém valores não finitos (NaN ou Inf).")

        # Cópia contígua evita mutar o array do chamador durante a normalização L2
        data = np.array(arr, dtype=np.float32, copy=True, order="C")
        if self._metric == "cosine" and data.shape[0] > 0:
            faiss.normalize_L2(data)
        return data

    def _prepare_query(self, query_vector: np.ndarray) -> np.ndarray:
        vec = np.asarray(query_vector, dtype=np.float32)
        if vec.ndim != 1:
            raise ValueError(f"O vetor de consulta deve ser 1D (D,); recebido ndim={vec.ndim}.")
        if vec.shape[0] != self._dimension:
            raise ValueError(
                f"Dimensão do vetor de consulta ({vec.shape[0]}) difere da dimensão do índice "
                f"({self._dimension})."
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError("O vetor de consulta contém valores não finitos (NaN ou Inf).")

        query_2d = np.array(vec.reshape(1, -1), dtype=np.float32, copy=True, order="C")
        if self._metric == "cosine":
            faiss.normalize_L2(query_2d)
        return query_2d

    def _to_score_and_distance(self, raw_value: float) -> tuple[float, float]:
        if self._metric == "cosine":
            # Produto interno de vetores L2-normalizados == similaridade do cosseno em [-1, 1]
            similarity = float(max(-1.0, min(1.0, raw_value)))
            distance = float(max(0.0, 1.0 - similarity))
            return similarity, distance

        # FAISS retorna distância L2 ao quadrado (||u - v||^2)
        l2_dist = math.sqrt(max(0.0, float(raw_value)))
        similarity = float(1.0 / (1.0 + l2_dist))
        return similarity, l2_dist

    def reset(self, dimension: int | None = None) -> None:
        self._id_map = []
        if dimension is None:
            if self._dimension > 0:
                self._index = self._build_faiss_index(self._dimension)
            else:
                self._index = None
            return

        if dimension <= 0:
            raise ValueError(f"A dimensão do índice deve ser > 0; recebido {dimension}.")

        self._dimension = int(dimension)
        self._index = self._build_faiss_index(self._dimension)

    def add(self, image_ids: list[str], vectors: np.ndarray) -> None:
        data = self._prepare_matrix(vectors)
        n_rows, dim = data.shape

        if len(image_ids) != n_rows:
            raise ValueError(
                f"Quantidade de image_ids ({len(image_ids)}) difere do número de vetores ({n_rows})."
            )
        if n_rows == 0:
            return

        if self._index is None:
            self.reset(dim)
        elif dim != self._dimension:
            raise ValueError(
                f"Dimensão dos vetores ({dim}) difere da dimensão do índice ({self._dimension})."
            )

        assert self._index is not None

        if self._index_type == "ivf_flat" and not self._index.is_trained:
            # Em coleções pequenas, ajusta nlist <= N para o k-means interno do FAISS treinar sem erro
            effective_nlist = min(self._nlist, n_rows)
            if effective_nlist != self._index.nlist:
                self._index = self._build_faiss_index(self._dimension, effective_nlist=effective_nlist)
            self._index.train(data)
            self._index.nprobe = min(self._nprobe, effective_nlist)

        self._index.add(data)
        self._id_map.extend(image_ids)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[IndexMatch]:
        if self._index is None or not self._id_map or top_k <= 0:
            return []

        query_2d = self._prepare_query(query_vector)
        effective_k = min(int(top_k), len(self._id_map))

        if self._index_type == "ivf_flat":
            self._index.nprobe = min(self._nprobe, self._index.nlist)
        elif self._index_type == "hnsw":
            self._index.hnsw.efSearch = self._ef_search

        raw_values, indices = self._index.search(query_2d, effective_k)

        candidates: list[tuple[str, float, float]] = []
        for raw_val, faiss_idx in zip(raw_values[0], indices[0]):
            pos = int(faiss_idx)
            if pos < 0 or pos >= len(self._id_map):
                continue
            score, distance = self._to_score_and_distance(float(raw_val))
            candidates.append((self._id_map[pos], score, distance))

        # Garante ordenação estrita por similaridade decrescente (RF05)
        candidates.sort(key=lambda item: (-item[1], item[2], item[0]))

        return [
            IndexMatch(image_id=img_id, score=score, distance=distance, rank=rank)
            for rank, (img_id, score, distance) in enumerate(candidates, start=1)
        ]

    @staticmethod
    def _meta_path_for(path: Path) -> Path:
        return path.with_suffix(".meta.json")

    def save(self, path: Path) -> None:
        if self._index is None or self._dimension <= 0:
            raise RuntimeError("Não é possível salvar um índice FAISS não inicializado.")

        path.parent.mkdir(parents=True, exist_ok=True)
        # serialize_index + Path.write_bytes garante compatibilidade com caminhos Unicode no Windows
        serialized = faiss.serialize_index(self._index)
        path.write_bytes(serialized.tobytes())

        meta = {
            "version": 1,
            "approach": self._approach.value,
            "index_type": self._index_type,
            "metric": self._metric,
            "dimension": self._dimension,
            "nlist": self._nlist,
            "nprobe": self._nprobe,
            "hnsw_m": self._hnsw_m,
            "ef_construction": self._ef_construction,
            "ef_search": self._ef_search,
            "image_ids": self._id_map,
        }
        meta_path = self._meta_path_for(path)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, path: Path) -> bool:
        meta_path = self._meta_path_for(path)
        if not path.exists() or not meta_path.exists():
            return False

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            image_ids = meta.get("image_ids")
            dimension = int(meta.get("dimension", 0))
            if not isinstance(image_ids, list) or dimension <= 0:
                return False

            raw_bytes = path.read_bytes()
            loaded_index = faiss.deserialize_index(np.frombuffer(raw_bytes, dtype=np.uint8))
            if int(loaded_index.d) != dimension or int(loaded_index.ntotal) != len(image_ids):
                return False
        except Exception:
            return False

        metric = meta.get("metric", self._metric)
        index_type = meta.get("index_type", self._index_type)
        if metric in _VALID_METRICS:
            self._metric = metric
        if index_type in _VALID_INDEX_TYPES:
            self._index_type = index_type

        self._dimension = dimension
        self._nlist = int(meta.get("nlist", self._nlist))
        self._nprobe = int(meta.get("nprobe", self._nprobe))
        self._hnsw_m = int(meta.get("hnsw_m", self._hnsw_m))
        self._ef_construction = int(meta.get("ef_construction", self._ef_construction))
        self._ef_search = int(meta.get("ef_search", self._ef_search))

        if self._index_type == "ivf_flat" and hasattr(loaded_index, "nprobe"):
            loaded_index.nprobe = min(self._nprobe, int(getattr(loaded_index, "nlist", self._nprobe)))
        elif self._index_type == "hnsw" and hasattr(loaded_index, "hnsw"):
            loaded_index.hnsw.efSearch = self._ef_search

        self._index = loaded_index
        self._id_map = [str(img_id) for img_id in image_ids]
        return True

    def size(self) -> int:
        return len(self._id_map)
