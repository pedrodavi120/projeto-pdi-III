# Experimentos do Engenheiro de Recuperação de Informação (Cleiton Mizael)
# Avalia:
#   1) Qualidade da recuperação (Precision@K, Recall@K, F1@K, MAP@K, MRR, nDCG@K)
#      comparando abordagens Tradicional (35D) vs. Profunda DINOv2 (384D) e métricas Cosine vs. L2;
#   2) Trade-off qualidade x velocidade entre estruturas FAISS (Flat, IVFFlat, HNSW) e seus parâmetros;
#   3) Desempenho por classe e diagnóstico de falhas (falsos positivos e falsos negativos).

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import faiss
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.core.interfaces.extractor import ApproachType
from app.modules.extraction.deep_dinov2 import DinoV2FeatureExtractor
from app.modules.extraction.traditional import TraditionalFeatureExtractor
from app.modules.retrieval.faiss_index import FaissVectorIndex, IndexType, MetricType
from app.storage.catalog import ImageCatalog
from app.storage.file_store import ImageFileStore

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_QUERIES_DIR = Path(r"C:\swedish-leaf-queries")
TOP_K_VALUES = (1, 5, 10, 20)


def _average_precision_at_k(relevances: list[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0 or k <= 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel:
            hits += 1
            precision_sum += hits / float(idx)
    denom = min(total_relevant, k)
    return precision_sum / float(denom) if denom > 0 else 0.0


def _ndcg_at_k(relevances: list[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0 or k <= 0:
        return 0.0
    dcg = sum(
        float(rel) / math.log2(idx + 1)
        for idx, rel in enumerate(relevances[:k], start=1)
        if rel
    )
    ideal_hits = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _reciprocal_rank(relevances: list[int]) -> float:
    for idx, rel in enumerate(relevances, start=1):
        if rel:
            return 1.0 / float(idx)
    return 0.0


def _load_collection_embeddings(
    catalog: ImageCatalog,
    file_store: ImageFileStore,
    trad: TraditionalFeatureExtractor,
    deep: DinoV2FeatureExtractor,
    cache_path: Path,
) -> tuple[list[str], list[str], list[str], np.ndarray, np.ndarray]:
    records = catalog.list_all()
    if not records:
        raise RuntimeError(
            "Coleção vazia em data/catalog.db. Execute experiments/pdi/prepare_collection.py antes."
        )

    expected_ids = [r.id for r in records]
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        cached_ids = cached["image_ids"].tolist()
        if cached_ids == expected_ids:
            return (
                cached_ids,
                cached["categories"].tolist(),
                cached["filenames"].tolist(),
                cached["trad_mat"].astype(np.float32),
                cached["deep_mat"].astype(np.float32),
            )

    trad_vecs: list[np.ndarray] = []
    deep_vecs: list[np.ndarray] = []
    categories: list[str] = []
    filenames: list[str] = []

    print(f"Extraindo vetores da coleção ({len(records)} imagens) para Tradicional e DINOv2...")
    for idx, rec in enumerate(records, start=1):
        raw = file_store.read_bytes(rec.stored_filename)
        trad_vecs.append(trad.extract(raw).vector)
        deep_vecs.append(deep.extract(raw).vector)
        categories.append(rec.category or "unknown")
        filenames.append(rec.original_filename)
        if idx % 100 == 0 or idx == len(records):
            print(f"  Coleção processada: {idx}/{len(records)}")

    trad_mat = np.vstack(trad_vecs).astype(np.float32)
    deep_mat = np.vstack(deep_vecs).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        image_ids=np.array(expected_ids),
        categories=np.array(categories),
        filenames=np.array(filenames),
        trad_mat=trad_mat,
        deep_mat=deep_mat,
    )
    return expected_ids, categories, filenames, trad_mat, deep_mat


def _load_external_queries(
    queries_dir: Path,
    trad: TraditionalFeatureExtractor,
    deep: DinoV2FeatureExtractor,
    cache_path: Path,
    max_per_class: int | None = None,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    if not queries_dir.exists():
        raise FileNotFoundError(
            f"Diretório de consultas externas não encontrado: {queries_dir}. "
            "Informe o caminho via --queries-dir."
        )

    class_dirs = sorted(
        [d for d in queries_dir.iterdir() if d.is_dir()],
        key=lambda d: (len(d.name), d.name),
    )
    items: list[tuple[str, Path]] = []
    for d in class_dirs:
        cls_name = d.name[:-1] if d.name.endswith("q") else d.name
        files = sorted(
            [f for f in d.iterdir() if f.is_file() and not f.name.startswith(".")],
            key=lambda p: p.name,
        )
        if max_per_class is not None:
            files = files[:max_per_class]
        for f in files:
            items.append((cls_name, f))

    if not items:
        raise RuntimeError(f"Nenhuma imagem de consulta encontrada em {queries_dir}.")

    expected_names = [f"{cls}:{p.name}" for cls, p in items]
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if cached["query_keys"].tolist() == expected_names:
            return (
                cached["query_names"].tolist(),
                cached["query_categories"].tolist(),
                cached["trad_queries"].astype(np.float32),
                cached["deep_queries"].astype(np.float32),
            )

    names: list[str] = []
    cats: list[str] = []
    trad_q: list[np.ndarray] = []
    deep_q: list[np.ndarray] = []

    print(f"Extraindo vetores das consultas externas ({len(items)} imagens)...")
    for cls_name, path in items:
        raw = path.read_bytes()
        trad_q.append(trad.extract(raw).vector)
        deep_q.append(deep.extract(raw).vector)
        names.append(path.name)
        cats.append(cls_name)

    trad_mat = np.vstack(trad_q).astype(np.float32)
    deep_mat = np.vstack(deep_q).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        query_keys=np.array(expected_names),
        query_names=np.array(names),
        query_categories=np.array(cats),
        trad_queries=trad_mat,
        deep_queries=deep_mat,
    )
    return names, cats, trad_mat, deep_mat


def _evaluate_retrieval_metrics(
    index: FaissVectorIndex,
    id_to_category: dict[str, str],
    class_counts: Counter[str],
    query_vectors: np.ndarray,
    query_categories: list[str],
    k_values: tuple[int, ...] = TOP_K_VALUES,
    *,
    repeats: int = 50,
    warmup: int = 5,
) -> tuple[dict[int, dict[str, float]], dict[str, float], list[list[str]]]:
    max_k = max(k_values)
    per_k_acc: dict[int, dict[str, list[float]]] = {
        k: {"precision": [], "recall": [], "f1": [], "ap": [], "ndcg": []}
        for k in k_values
    }
    rr_list: list[float] = []
    top10_id_lists: list[list[str]] = []

    # 1. Qualidade das consultas
    for q_vec, q_cat in zip(query_vectors, query_categories):
        matches = index.search(q_vec, max_k)
        matched_ids = [m.image_id for m in matches]
        top10_id_lists.append(matched_ids[:10])
        rels = [1 if id_to_category.get(m_id) == q_cat else 0 for m_id in matched_ids]
        total_rel = class_counts[q_cat]

        rr_list.append(_reciprocal_rank(rels))
        for k in k_values:
            hits_k = sum(rels[:k])
            prec = hits_k / float(k)
            rec = hits_k / float(total_rel) if total_rel > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            ap = _average_precision_at_k(rels, total_rel, k)
            ndcg = _ndcg_at_k(rels, total_rel, k)

            per_k_acc[k]["precision"].append(prec)
            per_k_acc[k]["recall"].append(rec)
            per_k_acc[k]["f1"].append(f1)
            per_k_acc[k]["ap"].append(ap)
            per_k_acc[k]["ndcg"].append(ndcg)

    # 2. Latência de busca (warm-up + repetições controladas)
    for _ in range(warmup):
        for q_vec in query_vectors:
            index.search(q_vec, 10)

    latencies_ms: list[float] = []
    for _ in range(repeats):
        for q_vec in query_vectors:
            t0 = time.perf_counter()
            index.search(q_vec, 10)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.array(latencies_ms, dtype=np.float64)
    timing = {
        "search_mean_ms": round(float(np.mean(lat_arr)), 4),
        "search_std_ms": round(float(np.std(lat_arr)), 4),
        "search_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "search_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "mrr": round(float(np.mean(rr_list)), 4),
    }

    summary_by_k: dict[int, dict[str, float]] = {}
    for k in k_values:
        summary_by_k[k] = {
            "precision_at_k": round(float(np.mean(per_k_acc[k]["precision"])), 4),
            "recall_at_k": round(float(np.mean(per_k_acc[k]["recall"])), 4),
            "f1_at_k": round(float(np.mean(per_k_acc[k]["f1"])), 4),
            "map_at_k": round(float(np.mean(per_k_acc[k]["ap"])), 4),
            "ndcg_at_k": round(float(np.mean(per_k_acc[k]["ndcg"])), 4),
            "mrr": timing["mrr"],
        }

    return summary_by_k, timing, top10_id_lists


def _measure_disk_size_kb(index: FaissVectorIndex) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tmp.faiss"
        index.save(path)
        meta_path = path.with_suffix(".meta.json")
        total_bytes = path.stat().st_size + meta_path.stat().st_size
        return round(total_bytes / 1024.0, 2)


def _analyze_per_class_and_errors(
    approach_label: str,
    index: FaissVectorIndex,
    id_to_category: dict[str, str],
    id_to_filename: dict[str, str],
    class_counts: Counter[str],
    query_names: list[str],
    query_categories: list[str],
    query_vectors: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_class: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"p1": [], "p5": [], "p10": [], "r10": [], "ap10": [], "rr": []}
    )
    confusion_pairs: Counter[str] = Counter()
    error_cases: list[dict[str, Any]] = []

    for q_name, q_cat, q_vec in zip(query_names, query_categories, query_vectors):
        matches = index.search(q_vec, 10)
        rels = [1 if id_to_category.get(m.image_id) == q_cat else 0 for m in matches]
        total_rel = class_counts[q_cat]

        p1 = float(rels[0]) if rels else 0.0
        p5 = sum(rels[:5]) / 5.0
        p10 = sum(rels[:10]) / 10.0
        r10 = sum(rels[:10]) / float(total_rel) if total_rel > 0 else 0.0
        ap10 = _average_precision_at_k(rels, total_rel, 10)
        rr = _reciprocal_rank(rels)

        by_class[q_cat]["p1"].append(p1)
        by_class[q_cat]["p5"].append(p5)
        by_class[q_cat]["p10"].append(p10)
        by_class[q_cat]["r10"].append(r10)
        by_class[q_cat]["ap10"].append(ap10)
        by_class[q_cat]["rr"].append(rr)

        false_positives_top5 = []
        for m in matches[:5]:
            pred_cat = id_to_category.get(m.image_id, "unknown")
            if pred_cat != q_cat:
                confusion_pairs[f"{q_cat} -> {pred_cat}"] += 1
                false_positives_top5.append(
                    {
                        "rank": m.rank,
                        "image_id": m.image_id,
                        "filename": id_to_filename.get(m.image_id, ""),
                        "predicted_category": pred_cat,
                        "score": round(m.score, 4),
                    }
                )

        missed_relevant_in_top10 = max(0, min(total_rel, 10) - sum(rels[:10]))
        if false_positives_top5 or missed_relevant_in_top10 > 0:
            error_cases.append(
                {
                    "query_filename": q_name,
                    "true_category": q_cat,
                    "p_at_5": round(p5, 4),
                    "p_at_10": round(p10, 4),
                    "ap_at_10": round(ap10, 4),
                    "missed_in_top10": missed_relevant_in_top10,
                    "false_positives_top5": false_positives_top5,
                }
            )

    class_rows: list[dict[str, Any]] = []
    for cls_name in sorted(by_class.keys(), key=lambda c: (len(c), c)):
        vals = by_class[cls_name]
        class_rows.append(
            {
                "approach": approach_label,
                "category": cls_name,
                "num_queries": len(vals["p10"]),
                "p_at_1": round(float(np.mean(vals["p1"])), 4),
                "p_at_5": round(float(np.mean(vals["p5"])), 4),
                "p_at_10": round(float(np.mean(vals["p10"])), 4),
                "r_at_10": round(float(np.mean(vals["r10"])), 4),
                "map_at_10": round(float(np.mean(vals["ap10"])), 4),
                "mrr": round(float(np.mean(vals["rr"])), 4),
            }
        )

    error_cases.sort(key=lambda c: (c["p_at_5"], c["ap_at_10"], c["query_filename"]))
    error_summary = {
        "approach": approach_label,
        "total_queries": len(query_names),
        "queries_with_top5_errors": sum(1 for c in error_cases if c["false_positives_top5"]),
        "top_confusion_pairs_top5": [
            {"pair": pair, "count": cnt} for pair, cnt in confusion_pairs.most_common(10)
        ],
        "worst_cases": error_cases[:10],
    }
    return class_rows, error_summary


def _plot_quality_vs_topk(rows: list[dict[str, Any]], out_path: Path) -> None:
    cosine_rows = [r for r in rows if r["metric"] == "cosine"]
    trad = sorted([r for r in cosine_rows if r["approach"] == "traditional"], key=lambda r: r["top_k"])
    deep = sorted([r for r in cosine_rows if r["approach"] == "deep"], key=lambda r: r["top_k"])

    ks = [r["top_k"] for r in trad]
    metrics = [
        ("precision_at_k", "Precision@K"),
        ("recall_at_k", "Recall@K"),
        ("map_at_k", "MAP@K"),
        ("ndcg_at_k", "nDCG@K"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()
    for ax, (key, title) in zip(axes, metrics):
        ax.plot(ks, [r[key] for r in trad], marker="o", linewidth=2, label="Tradicional (35D)")
        ax.plot(ks, [r[key] for r in deep], marker="s", linewidth=2, label="Profunda — DINOv2 (384D)")
        ax.set_title(title)
        ax.set_xlabel("top_k (K)")
        ax.set_ylabel("Pontuação")
        ax.set_xticks(ks)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)

    fig.suptitle("Qualidade da Recuperação por top_k — FAISS IndexFlatIP (Cosseno)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_index_tradeoff(rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (approach, title) in zip(
        axes,
        [("traditional", "Tradicional (35D)"), ("deep", "Profunda — DINOv2 (384D)")],
    ):
        subset = [r for r in rows if r["approach"] == approach]
        labels = [r["config_label"] for r in subset]
        latencies = [r["search_mean_ms"] for r in subset]
        ann_recalls = [r["ann_recall_at_10"] * 100.0 for r in subset]

        x = np.arange(len(labels))
        ax_bar = ax.bar(x, ann_recalls, width=0.55, alpha=0.8, color="#2563eb", label="Fidelidade ao Exato (%)")
        ax.set_ylabel("Fidelidade ao Flat — Recall@10 (%)", color="#1e40af")
        ax.set_ylim(0, 112)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.set_title(title)

        for bar, val in zip(ax_bar, ann_recalls):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7)

        ax2 = ax.twinx()
        ax2.plot(x, latencies, color="#dc2626", marker="o", linewidth=2, label="Latência média (ms)")
        ax2.set_ylabel("Latência média de busca (ms)", color="#b91c1c")

        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2, loc="lower right", fontsize=8)

    fig.suptitle("Trade-off Fidelidade vs. Latência por Estrutura e Parâmetro FAISS", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_per_class(class_rows: list[dict[str, Any]], out_path: Path) -> None:
    trad = [r for r in class_rows if r["approach"] == "traditional"]
    deep = [r for r in class_rows if r["approach"] == "deep"]
    cats = [r["category"] for r in trad]
    x = np.arange(len(cats))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, [r["p_at_10"] for r in trad], width, label="Tradicional (35D)")
    ax.bar(x + width / 2, [r["p_at_10"] for r in deep], width, label="Profunda — DINOv2 (384D)")
    ax.set_title("Precision@10 por Classe de Folha (FAISS IndexFlatIP — Cosseno)")
    ax.set_xlabel("Classe (Swedish Leaf)")
    ax.set_ylabel("Precision@10")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=35, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa os experimentos de Recuperação de Informação (FAISS) — Cleiton Mizael."
    )
    parser.add_argument("--queries-dir", type=Path, default=DEFAULT_QUERIES_DIR)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    settings = Settings.from_env()
    catalog = ImageCatalog(settings.db_path)
    file_store = ImageFileStore(
        settings.images_dir,
        max_size_bytes=settings.max_upload_size_bytes,
        allowed_formats=settings.allowed_image_formats,
    )

    trad = TraditionalFeatureExtractor()
    deep = DinoV2FeatureExtractor()

    col_ids, col_cats, col_files, trad_mat, deep_mat = _load_collection_embeddings(
        catalog, file_store, trad, deep, RESULTS_DIR / "collection_embeddings_cache.npz"
    )
    q_names, q_cats, trad_q, deep_q = _load_external_queries(
        args.queries_dir,
        trad,
        deep,
        RESULTS_DIR / "queries_embeddings_cache.npz",
        max_per_class=args.max_per_class,
    )

    id_to_category = dict(zip(col_ids, col_cats))
    id_to_filename = dict(zip(col_ids, col_files))
    class_counts = Counter(col_cats)

    missing_cats = sorted({c for c in q_cats if class_counts[c] == 0})
    if missing_cats:
        print(
            f"[AVISO] Categorias de consulta ausentes na coleção indexada: {missing_cats}. "
            "Verifique os nomes das subpastas em --queries-dir."
        )

    approaches_data: list[tuple[ApproachType, np.ndarray, np.ndarray]] = [
        (ApproachType.TRADITIONAL, trad_mat, trad_q),
        (ApproachType.DEEP, deep_mat, deep_q),
    ]

    # ------------------------------------------------------------------
    # Experimento 1: Qualidade por Abordagem, Métrica (Cosine vs L2) e top_k
    # ------------------------------------------------------------------
    quality_rows: list[dict[str, Any]] = []
    exact_baselines: dict[str, list[list[str]]] = {}
    class_rows_all: list[dict[str, Any]] = []
    error_reports: dict[str, Any] = {}

    for approach, col_mat, q_mat in approaches_data:
        for metric in ("cosine", "l2"):
            idx = FaissVectorIndex(approach, metric=metric, index_type="flat")
            idx.reset(col_mat.shape[1])
            idx.add(col_ids, col_mat)

            by_k, timing, top10_ids = _evaluate_retrieval_metrics(
                idx, id_to_category, class_counts, q_mat, q_cats, repeats=args.repeats
            )
            if metric == "cosine":
                exact_baselines[approach.value] = top10_ids
                cls_rows, err_rep = _analyze_per_class_and_errors(
                    approach.value,
                    idx,
                    id_to_category,
                    id_to_filename,
                    class_counts,
                    q_names,
                    q_cats,
                    q_mat,
                )
                class_rows_all.extend(cls_rows)
                error_reports[approach.value] = err_rep

            for k in TOP_K_VALUES:
                m = by_k[k]
                quality_rows.append(
                    {
                        "approach": approach.value,
                        "dimension": col_mat.shape[1],
                        "metric": metric,
                        "index_type": "flat",
                        "top_k": k,
                        "precision_at_k": m["precision_at_k"],
                        "recall_at_k": m["recall_at_k"],
                        "f1_at_k": m["f1_at_k"],
                        "map_at_k": m["map_at_k"],
                        "ndcg_at_k": m["ndcg_at_k"],
                        "mrr": m["mrr"],
                        "search_mean_ms": timing["search_mean_ms"],
                        "search_p50_ms": timing["search_p50_ms"],
                        "search_p95_ms": timing["search_p95_ms"],
                    }
                )
            print(
                f"[Exp 1 | {approach.value:11s} | {metric:6s}] "
                f"P@1={by_k[1]['precision_at_k']:.3f} P@5={by_k[5]['precision_at_k']:.3f} "
                f"P@10={by_k[10]['precision_at_k']:.3f} MAP@10={by_k[10]['map_at_k']:.3f} "
                f"MRR={timing['mrr']:.3f} ({timing['search_mean_ms']:.4f} ms)"
            )

    # ------------------------------------------------------------------
    # Experimento 2: Estruturas e Parâmetros do FAISS (Flat vs IVFFlat vs HNSW)
    # ------------------------------------------------------------------
    index_configs: list[tuple[str, IndexType, MetricType, dict[str, int]]] = [
        ("FlatIP (Cos)", "flat", "cosine", {}),
        ("FlatL2 (L2)", "flat", "l2", {}),
        ("IVF np=1", "ivf_flat", "cosine", {"nlist": 16, "nprobe": 1}),
        ("IVF np=2", "ivf_flat", "cosine", {"nlist": 16, "nprobe": 2}),
        ("IVF np=4", "ivf_flat", "cosine", {"nlist": 16, "nprobe": 4}),
        ("IVF np=8", "ivf_flat", "cosine", {"nlist": 16, "nprobe": 8}),
        ("IVF np=16", "ivf_flat", "cosine", {"nlist": 16, "nprobe": 16}),
        ("HNSW ef=4", "hnsw", "cosine", {"hnsw_m": 16, "ef_construction": 40, "ef_search": 4}),
        ("HNSW ef=8", "hnsw", "cosine", {"hnsw_m": 16, "ef_construction": 40, "ef_search": 8}),
        ("HNSW ef=16", "hnsw", "cosine", {"hnsw_m": 16, "ef_construction": 40, "ef_search": 16}),
        ("HNSW ef=32", "hnsw", "cosine", {"hnsw_m": 16, "ef_construction": 40, "ef_search": 32}),
        ("HNSW ef=64", "hnsw", "cosine", {"hnsw_m": 16, "ef_construction": 40, "ef_search": 64}),
    ]

    index_rows: list[dict[str, Any]] = []
    for approach, col_mat, q_mat in approaches_data:
        baseline_lists = exact_baselines[approach.value]
        for label, idx_type, metric, params in index_configs:
            idx = FaissVectorIndex(approach, metric=metric, index_type=idx_type, **params)
            t_build = time.perf_counter()
            idx.reset(col_mat.shape[1])
            idx.add(col_ids, col_mat)
            build_ms = (time.perf_counter() - t_build) * 1000.0
            disk_kb = _measure_disk_size_kb(idx)

            by_k, timing, top10_ids = _evaluate_retrieval_metrics(
                idx, id_to_category, class_counts, q_mat, q_cats, k_values=(5, 10), repeats=args.repeats
            )

            # Fidelidade ao índice exato: fração dos top-10 do Flat recuperados pelo índice testado
            ann_recalls = [
                len(set(approx_ids) & set(exact_ids)) / float(len(exact_ids))
                for approx_ids, exact_ids in zip(top10_ids, baseline_lists)
                if exact_ids
            ]
            ann_recall_10 = round(float(np.mean(ann_recalls)), 4)

            index_rows.append(
                {
                    "approach": approach.value,
                    "config_label": label,
                    "index_type": idx_type,
                    "metric": metric,
                    "params": json.dumps(params, sort_keys=True),
                    "build_ms": round(build_ms, 4),
                    "disk_size_kb": disk_kb,
                    "search_mean_ms": timing["search_mean_ms"],
                    "search_p50_ms": timing["search_p50_ms"],
                    "search_p95_ms": timing["search_p95_ms"],
                    "ann_recall_at_10": ann_recall_10,
                    "p_at_5": by_k[5]["precision_at_k"],
                    "p_at_10": by_k[10]["precision_at_k"],
                    "map_at_10": by_k[10]["map_at_k"],
                    "mrr": timing["mrr"],
                }
            )
            print(
                f"[Exp 2 | {approach.value:11s} | {label:12s}] "
                f"ANN@10={ann_recall_10:.3f} P@10={by_k[10]['precision_at_k']:.3f} "
                f"build={build_ms:.2f}ms search={timing['search_mean_ms']:.4f}ms disk={disk_kb:.1f}KB"
            )

    # Salva CSVs
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(RESULTS_DIR / "resultados_qualidade_topk.csv", quality_rows)
    _write_csv(RESULTS_DIR / "resultados_indices_faiss.csv", index_rows)
    _write_csv(RESULTS_DIR / "resultados_por_classe.csv", class_rows_all)

    (RESULTS_DIR / "analise_erros_ir.json").write_text(
        json.dumps(error_reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "faiss_version": getattr(faiss, "__version__", "unknown"),
            "collection_size": len(col_ids),
            "num_classes": len(class_counts),
            "num_external_queries": len(q_names),
            "repeats_timing": args.repeats,
        },
        "quality_by_topk": quality_rows,
        "faiss_index_comparison": index_rows,
        "per_class_metrics": class_rows_all,
        "error_analysis": error_reports,
    }
    (RESULTS_DIR / "resumo_ir.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Gera gráficos PNG
    _plot_quality_vs_topk(quality_rows, RESULTS_DIR / "grafico_qualidade_topk.png")
    _plot_index_tradeoff(index_rows, RESULTS_DIR / "grafico_indices_tradeoff.png")
    _plot_per_class(class_rows_all, RESULTS_DIR / "grafico_desempenho_classes.png")

    print(f"\nExperimentos de RI concluídos! Resultados salvos em: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
