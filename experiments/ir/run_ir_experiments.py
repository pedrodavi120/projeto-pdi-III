# Experimentos do Engenheiro de Recuperação de Informação (Cleiton Mizael)
# Tarefa: Identificação de instâncias (imagem exata correspondente, image_id idêntico)
# Métricas principais de qualidade (2): Recall@K (K in {1, 5, 10, 20}) e MRR.
# Avalia:
#   1) Qualidade da identificação (Tradicional 35D vs. DINOv2 384D; Cosine vs. L2) por top_k e cenário;
#   2) Trade-off qualidade x velocidade entre estruturas FAISS (Flat, IVFFlat, HNSW) e seus parâmetros;
#   3) Diagnóstico de falhas (falsos positivos no topo e falsos negativos fora do Top-K).

from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import cv2
import faiss
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.core.interfaces.extractor import ApproachType
from app.modules.extraction.deep_dinov2 import DinoV2FeatureExtractor
from app.modules.extraction.traditional import TraditionalFeatureExtractor
from app.modules.retrieval.faiss_index import FaissVectorIndex, IndexType, MetricType
from app.storage.catalog import ImageCatalog, ImageRecord
from app.storage.file_store import ImageFileStore

RESULTS_DIR = Path(__file__).resolve().parent / "results"
TOP_K_VALUES = (1, 5, 10, 20)


# ------------------------------------------------------------------
# Geração determinística de consultas externas realistas (RF08)
# ------------------------------------------------------------------
def _bytes_to_rgb(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _encode_jpg(rgb: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _border_color(rgb: np.ndarray) -> tuple[int, int, int]:
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    med = np.median(border, axis=0).astype(int)
    return int(med[0]), int(med[1]), int(med[2])


def _apply_scale(rgb: np.ndarray, factor: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    new_w, new_h = max(16, int(round(w * factor))), max(16, int(round(h * factor)))
    interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(rgb, (new_w, new_h), interpolation=interp)


def _apply_rotation(rgb: np.ndarray, angle: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(
        rgb, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_border_color(rgb)
    )


def _apply_brightness_contrast(rgb: np.ndarray, delta: int, alpha: float) -> np.ndarray:
    adjusted = (rgb.astype(np.float32) - 127.5) * alpha + 127.5 + float(delta)
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def _apply_blur_noise(
    rgb: np.ndarray, ksize: int, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    blurred = cv2.GaussianBlur(rgb, (ksize, ksize), 0) if ksize > 1 else rgb
    noise = rng.normal(0.0, sigma, size=blurred.shape)
    return np.clip(blurred.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _build_query_scenarios(
    rng: np.random.Generator,
) -> list[tuple[str, str, Callable[[np.ndarray], bytes]]]:
    def _combined(rgb: np.ndarray) -> bytes:
        img = _apply_rotation(rgb, 12.0)
        img = _apply_scale(img, 0.90)
        img = _apply_brightness_contrast(img, delta=15, alpha=1.0)
        img = _apply_blur_noise(img, ksize=1, sigma=8.0, rng=rng)
        return _encode_jpg(img, quality=85)

    return [
        ("jpeg_q75", "Recompressão JPEG (q=75)", lambda rgb: _encode_jpg(rgb, quality=75)),
        ("escala_0.80x", "Escala moderada (0.80x)", lambda rgb: _encode_jpg(_apply_scale(rgb, 0.80))),
        ("rotacao_20deg", "Rotação moderada (20°)", lambda rgb: _encode_jpg(_apply_rotation(rgb, 20.0))),
        (
            "brilho_+25_contraste_0.85",
            "Iluminação (+25) e contraste (0.85x)",
            lambda rgb: _encode_jpg(_apply_brightness_contrast(rgb, delta=25, alpha=0.85)),
        ),
        (
            "gauss3_ruido15",
            "Borramento (3x3) + ruído (σ=15)",
            lambda rgb: _encode_jpg(_apply_blur_noise(rgb, ksize=3, sigma=15.0, rng=rng)),
        ),
        ("combinado", "Combinado (12°, 0.9x, +15, σ=8)", _combined),
    ]


def _select_reference_instances(records: list[ImageRecord], count: int) -> list[ImageRecord]:
    if len(records) <= count:
        return list(records)
    indices = np.linspace(0, len(records) - 1, num=count, dtype=int)
    return [records[int(i)] for i in indices]


# ------------------------------------------------------------------
# Extração e cache da coleção e consultas externas
# ------------------------------------------------------------------
def _load_collection_embeddings(
    catalog: ImageCatalog,
    file_store: ImageFileStore,
    trad: TraditionalFeatureExtractor,
    deep: DinoV2FeatureExtractor,
    cache_path: Path,
) -> tuple[list[ImageRecord], list[str], list[str], np.ndarray, np.ndarray]:
    records = catalog.list_all()
    if not records:
        raise RuntimeError(
            "Coleção vazia em data/catalog.db. Execute experiments/pdi/prepare_collection.py antes."
        )

    expected_ids = [r.id for r in records]
    filenames = [r.original_filename for r in records]
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if cached["image_ids"].tolist() == expected_ids:
            return (
                records,
                expected_ids,
                filenames,
                cached["trad_mat"].astype(np.float32),
                cached["deep_mat"].astype(np.float32),
            )

    trad_vecs: list[np.ndarray] = []
    deep_vecs: list[np.ndarray] = []

    print(f"Extraindo vetores da coleção ({len(records)} imagens) para Tradicional e DINOv2...")
    for idx, rec in enumerate(records, start=1):
        raw = file_store.read_bytes(rec.stored_filename)
        trad_vecs.append(trad.extract(raw).vector)
        deep_vecs.append(deep.extract(raw).vector)
        if idx % 100 == 0 or idx == len(records):
            print(f"  Coleção processada: {idx}/{len(records)}")

    trad_mat = np.vstack(trad_vecs).astype(np.float32)
    deep_mat = np.vstack(deep_vecs).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        image_ids=np.array(expected_ids),
        trad_mat=trad_mat,
        deep_mat=deep_mat,
    )
    return records, expected_ids, filenames, trad_mat, deep_mat


def _build_external_instance_queries(
    records: list[ImageRecord],
    file_store: ImageFileStore,
    trad: TraditionalFeatureExtractor,
    deep: DinoV2FeatureExtractor,
    cache_path: Path,
    *,
    num_instances: int,
) -> tuple[list[str], list[str], list[str], list[str], np.ndarray, np.ndarray]:
    ref_records = _select_reference_instances(records, count=num_instances)
    rng = np.random.default_rng(42)
    scenarios = _build_query_scenarios(rng)

    expected_keys = [f"{rec.id}:{s_key}" for rec in ref_records for s_key, _, _ in scenarios]
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if cached["query_keys"].tolist() == expected_keys:
            return (
                cached["target_ids"].tolist(),
                cached["target_filenames"].tolist(),
                cached["scenario_keys"].tolist(),
                cached["scenario_labels"].tolist(),
                cached["trad_queries"].astype(np.float32),
                cached["deep_queries"].astype(np.float32),
            )

    target_ids: list[str] = []
    target_filenames: list[str] = []
    scenario_keys: list[str] = []
    scenario_labels: list[str] = []
    trad_q: list[np.ndarray] = []
    deep_q: list[np.ndarray] = []

    total_q = len(ref_records) * len(scenarios)
    print(f"Gerando e extraindo {total_q} consultas externas ({len(ref_records)} instâncias × {len(scenarios)} cenários)...")
    done = 0
    for rec in ref_records:
        rgb = _bytes_to_rgb(file_store.read_bytes(rec.stored_filename))
        for s_key, s_label, transform_fn in scenarios:
            q_bytes = transform_fn(rgb)
            trad_q.append(trad.extract(q_bytes).vector)
            deep_q.append(deep.extract(q_bytes).vector)
            target_ids.append(rec.id)
            target_filenames.append(rec.original_filename)
            scenario_keys.append(s_key)
            scenario_labels.append(s_label)
            done += 1
        if done % 60 == 0 or done == total_q:
            print(f"  Consultas processadas: {done}/{total_q}")

    trad_mat = np.vstack(trad_q).astype(np.float32)
    deep_mat = np.vstack(deep_q).astype(np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        query_keys=np.array(expected_keys),
        target_ids=np.array(target_ids),
        target_filenames=np.array(target_filenames),
        scenario_keys=np.array(scenario_keys),
        scenario_labels=np.array(scenario_labels),
        trad_queries=trad_mat,
        deep_queries=deep_mat,
    )
    return target_ids, target_filenames, scenario_keys, scenario_labels, trad_mat, deep_mat


# ------------------------------------------------------------------
# Avaliação: apenas Recall@K e MRR + latência FAISS
# ------------------------------------------------------------------
def _evaluate_identification_metrics(
    index: FaissVectorIndex,
    query_vectors: np.ndarray,
    target_ids: list[str],
    k_values: tuple[int, ...] = TOP_K_VALUES,
    *,
    repeats: int = 30,
    warmup: int = 5,
) -> tuple[dict[int, float], dict[str, float], list[list[str]]]:
    max_k = max(k_values)
    hits_by_k: dict[int, list[float]] = {k: [] for k in k_values}
    rr_list: list[float] = []
    top10_id_lists: list[list[str]] = []

    for q_vec, target_id in zip(query_vectors, target_ids):
        matches = index.search(q_vec, max_k)
        matched_ids = [m.image_id for m in matches]
        top10_id_lists.append(matched_ids[:10])

        rank_pos: int | None = None
        for pos, m_id in enumerate(matched_ids, start=1):
            if m_id == target_id:
                rank_pos = pos
                break

        rr_list.append((1.0 / float(rank_pos)) if rank_pos is not None else 0.0)
        for k in k_values:
            hits_by_k[k].append(1.0 if (rank_pos is not None and rank_pos <= k) else 0.0)

    # Latência de busca controlada (warm-up + repetições)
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
        "mrr": round(float(np.mean(rr_list)), 4),
        "search_mean_ms": round(float(np.mean(lat_arr)), 4),
        "search_std_ms": round(float(np.std(lat_arr)), 4),
        "search_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "search_p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
    }
    recall_by_k = {k: round(float(np.mean(hits_by_k[k])), 4) for k in k_values}
    return recall_by_k, timing, top10_id_lists


def _measure_disk_size_kb(index: FaissVectorIndex) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tmp.faiss"
        index.save(path)
        meta_path = path.with_suffix(".meta.json")
        total_bytes = path.stat().st_size + meta_path.stat().st_size
        return round(total_bytes / 1024.0, 2)


def _analyze_scenarios_and_errors(
    approach_label: str,
    index: FaissVectorIndex,
    id_to_filename: dict[str, str],
    target_ids: list[str],
    target_filenames: list[str],
    scenario_keys: list[str],
    scenario_labels: list[str],
    query_vectors: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_scenario: dict[str, dict[str, Any]] = {}
    scenario_order: list[str] = []

    false_negatives_top1 = 0
    false_negatives_top5 = 0
    false_negatives_top10 = 0
    error_cases: list[dict[str, Any]] = []

    max_k = max(TOP_K_VALUES)
    for t_id, t_fname, s_key, s_label, q_vec in zip(
        target_ids, target_filenames, scenario_keys, scenario_labels, query_vectors
    ):
        if s_key not in by_scenario:
            scenario_order.append(s_key)
            by_scenario[s_key] = {"label": s_label, "r1": [], "r5": [], "r10": [], "r20": [], "rr": []}

        matches = index.search(q_vec, max_k)
        rank_pos: int | None = None
        target_score: float | None = None
        for pos, m in enumerate(matches, start=1):
            if m.image_id == t_id:
                rank_pos = pos
                target_score = m.score
                break

        r1 = 1.0 if (rank_pos is not None and rank_pos <= 1) else 0.0
        r5 = 1.0 if (rank_pos is not None and rank_pos <= 5) else 0.0
        r10 = 1.0 if (rank_pos is not None and rank_pos <= 10) else 0.0
        r20 = 1.0 if (rank_pos is not None and rank_pos <= 20) else 0.0
        rr = (1.0 / float(rank_pos)) if rank_pos is not None else 0.0

        by_scenario[s_key]["r1"].append(r1)
        by_scenario[s_key]["r5"].append(r5)
        by_scenario[s_key]["r10"].append(r10)
        by_scenario[s_key]["r20"].append(r20)
        by_scenario[s_key]["rr"].append(rr)

        if rank_pos is None or rank_pos > 1:
            false_negatives_top1 += 1
        if rank_pos is None or rank_pos > 5:
            false_negatives_top5 += 1
        if rank_pos is None or rank_pos > 10:
            false_negatives_top10 += 1

        if rank_pos is None or rank_pos > 1:
            # Falsos positivos: imagens incorretas posicionadas acima do alvo no Top-5
            fp_limit = min(5, (rank_pos - 1) if rank_pos is not None else 5)
            false_positives = [
                {
                    "rank": m.rank,
                    "image_id": m.image_id,
                    "filename": id_to_filename.get(m.image_id, ""),
                    "score": round(m.score, 4),
                    "distance": round(m.distance, 4),
                }
                for m in matches[:fp_limit]
                if m.image_id != t_id
            ]
            error_cases.append(
                {
                    "scenario": s_key,
                    "scenario_label": s_label,
                    "target_image_id": t_id,
                    "target_filename": t_fname,
                    "target_rank": rank_pos,  # None significa fora do Top-20
                    "target_score": round(target_score, 4) if target_score is not None else None,
                    "reciprocal_rank": round(rr, 4),
                    "false_positives_above_target": false_positives,
                }
            )

    scenario_rows: list[dict[str, Any]] = []
    for s_key in scenario_order:
        vals = by_scenario[s_key]
        scenario_rows.append(
            {
                "approach": approach_label,
                "scenario": s_key,
                "scenario_label": vals["label"],
                "num_queries": len(vals["rr"]),
                "recall_at_1": round(float(np.mean(vals["r1"])), 4),
                "recall_at_5": round(float(np.mean(vals["r5"])), 4),
                "recall_at_10": round(float(np.mean(vals["r10"])), 4),
                "recall_at_20": round(float(np.mean(vals["r20"])), 4),
                "mrr": round(float(np.mean(vals["rr"])), 4),
            }
        )

    # Ordena piores falhas primeiro (fora do Top-20 ou menor reciprocal_rank)
    error_cases.sort(key=lambda c: (c["reciprocal_rank"], c["scenario"], c["target_filename"]))
    errors_by_scenario: dict[str, int] = defaultdict(int)
    for err in error_cases:
        errors_by_scenario[err["scenario"]] += 1

    error_summary = {
        "approach": approach_label,
        "total_queries": len(target_ids),
        "misses_top1": false_negatives_top1,
        "misses_top5": false_negatives_top5,
        "misses_top10": false_negatives_top10,
        "misses_top1_by_scenario": dict(errors_by_scenario),
        "worst_cases": error_cases[:15],
    }
    return scenario_rows, error_summary


# ------------------------------------------------------------------
# Gráficos estatísticos (PNG)
# ------------------------------------------------------------------
def _plot_quality_identification(rows: list[dict[str, Any]], out_path: Path) -> None:
    cosine_rows = [r for r in rows if r["metric"] == "cosine"]
    trad = sorted([r for r in cosine_rows if r["approach"] == "traditional"], key=lambda r: r["top_k"])
    deep = sorted([r for r in cosine_rows if r["approach"] == "deep"], key=lambda r: r["top_k"])

    ks = [r["top_k"] for r in trad]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Painel esquerdo: Recall@K
    ax1.plot(ks, [r["recall_at_k"] * 100.0 for r in trad], marker="o", linewidth=2, label="Tradicional (35D)")
    ax1.plot(ks, [r["recall_at_k"] * 100.0 for r in deep], marker="s", linewidth=2, label="Profunda — DINOv2 (384D)")
    ax1.set_title("Recall@K na Identificação de Instâncias")
    ax1.set_xlabel("top_k (K)")
    ax1.set_ylabel("Recall@K (%)")
    ax1.set_xticks(ks)
    ax1.set_ylim(0.0, 108.0)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    # Painel direito: MRR (Cosseno vs. L2)
    labels = ["Tradicional\n(Cosseno)", "Tradicional\n(L2)", "DINOv2\n(Cosseno)", "DINOv2\n(L2)"]
    mrr_vals = []
    for ap in ("traditional", "deep"):
        for met in ("cosine", "l2"):
            match = next(r for r in rows if r["approach"] == ap and r["metric"] == met and r["top_k"] == 1)
            mrr_vals.append(match["mrr"])

    colors = ["#2563eb", "#60a5fa", "#16a34a", "#4ade80"]
    bars = ax2.bar(labels, mrr_vals, color=colors, width=0.55)
    ax2.set_title("MRR Global — Cosseno vs. Euclidiana L2")
    ax2.set_ylabel("MRR (0 a 1)")
    ax2.set_ylim(0.0, 1.12)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, mrr_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Qualidade da Identificação de Imagens — Recall@K e MRR (FAISS Flat)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_scenarios(scenario_rows: list[dict[str, Any]], out_path: Path) -> None:
    trad = [r for r in scenario_rows if r["approach"] == "traditional"]
    deep = [r for r in scenario_rows if r["approach"] == "deep"]
    labels = [r["scenario"] for r in trad]
    x = np.arange(len(labels))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.bar(x - width / 2, [r["recall_at_1"] * 100.0 for r in trad], width, label="Tradicional (35D)")
    ax1.bar(x + width / 2, [r["recall_at_1"] * 100.0 for r in deep], width, label="Profunda — DINOv2 (384D)")
    ax1.set_title("Recall@1 (%) por Cenário de Consulta")
    ax1.set_ylabel("Recall@1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax1.set_ylim(0.0, 110.0)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    ax2.bar(x - width / 2, [r["mrr"] for r in trad], width, label="Tradicional (35D)")
    ax2.bar(x + width / 2, [r["mrr"] for r in deep], width, label="Profunda — DINOv2 (384D)")
    ax2.set_title("MRR por Cenário de Consulta")
    ax2.set_ylabel("MRR (0 a 1)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax2.set_ylim(0.0, 1.12)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    fig.suptitle("Desempenho de Identificação por Cenário Externo (FAISS IndexFlatIP)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_index_tradeoff(rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax, (approach, title) in zip(
        axes,
        [("traditional", "Tradicional (35D)"), ("deep", "Profunda — DINOv2 (384D)")],
    ):
        subset = [r for r in rows if r["approach"] == approach]
        labels = [r["config_label"] for r in subset]
        mrrs = [r["mrr"] for r in subset]
        latencies = [r["search_mean_ms"] for r in subset]

        x = np.arange(len(labels))
        bars = ax.bar(x, mrrs, width=0.55, alpha=0.82, color="#2563eb", label="MRR (Identificação)")
        ax.set_ylabel("MRR (0 a 1)", color="#1e40af")
        ax.set_ylim(0.0, 1.14)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.set_title(title)

        for bar, val in zip(bars, mrrs):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7)

        ax2 = ax.twinx()
        ax2.plot(x, latencies, color="#dc2626", marker="o", linewidth=2, label="Latência média (ms)")
        ax2.set_ylabel("Latência média de busca (ms)", color="#b91c1c")

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)

    fig.suptitle("Trade-off Qualidade (MRR) vs. Latência por Estrutura e Parâmetro FAISS", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------
# Execução principal
# ------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa os experimentos de RI (FAISS — identificação de instâncias) — Cleiton Mizael."
    )
    parser.add_argument("--num-instances", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=30)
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

    records, col_ids, col_files, trad_mat, deep_mat = _load_collection_embeddings(
        catalog, file_store, trad, deep, RESULTS_DIR / "collection_embeddings_cache.npz"
    )
    t_ids, t_fnames, s_keys, s_labels, trad_q, deep_q = _build_external_instance_queries(
        records,
        file_store,
        trad,
        deep,
        RESULTS_DIR / "instance_queries_cache.npz",
        num_instances=args.num_instances,
    )

    id_to_filename = dict(zip(col_ids, col_files))
    approaches_data: list[tuple[ApproachType, np.ndarray, np.ndarray]] = [
        (ApproachType.TRADITIONAL, trad_mat, trad_q),
        (ApproachType.DEEP, deep_mat, deep_q),
    ]

    # ------------------------------------------------------------------
    # Experimento 1: Recall@K e MRR (Tradicional vs. DINOv2; Cosine vs. L2)
    # ------------------------------------------------------------------
    quality_rows: list[dict[str, Any]] = []
    exact_baselines: dict[str, list[list[str]]] = {}
    scenario_rows_all: list[dict[str, Any]] = []
    error_reports: dict[str, Any] = {}

    for approach, col_mat, q_mat in approaches_data:
        for metric in ("cosine", "l2"):
            idx = FaissVectorIndex(approach, metric=metric, index_type="flat")
            idx.reset(col_mat.shape[1])
            idx.add(col_ids, col_mat)

            recall_by_k, timing, top10_ids = _evaluate_identification_metrics(
                idx, q_mat, t_ids, repeats=args.repeats
            )
            if metric == "cosine":
                exact_baselines[approach.value] = top10_ids
                sc_rows, err_rep = _analyze_scenarios_and_errors(
                    approach.value,
                    idx,
                    id_to_filename,
                    t_ids,
                    t_fnames,
                    s_keys,
                    s_labels,
                    q_mat,
                )
                scenario_rows_all.extend(sc_rows)
                error_reports[approach.value] = err_rep

            for k in TOP_K_VALUES:
                quality_rows.append(
                    {
                        "approach": approach.value,
                        "dimension": col_mat.shape[1],
                        "metric": metric,
                        "index_type": "flat",
                        "top_k": k,
                        "recall_at_k": recall_by_k[k],
                        "mrr": timing["mrr"],
                        "search_mean_ms": timing["search_mean_ms"],
                        "search_p50_ms": timing["search_p50_ms"],
                        "search_p95_ms": timing["search_p95_ms"],
                    }
                )
            print(
                f"[Exp 1 | {approach.value:11s} | {metric:6s}] "
                f"R@1={recall_by_k[1]:.3f} R@5={recall_by_k[5]:.3f} "
                f"R@10={recall_by_k[10]:.3f} R@20={recall_by_k[20]:.3f} "
                f"MRR={timing['mrr']:.3f} ({timing['search_mean_ms']:.4f} ms)"
            )

    # ------------------------------------------------------------------
    # Experimento 2: Estruturas e Parâmetros FAISS (Flat vs. IVFFlat vs. HNSW)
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

            recall_by_k, timing, top10_ids = _evaluate_identification_metrics(
                idx, q_mat, t_ids, k_values=(1, 5, 10, 20), repeats=args.repeats
            )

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
                    "ann_fidelity_at_10": ann_recall_10,
                    "recall_at_1": recall_by_k[1],
                    "recall_at_5": recall_by_k[5],
                    "recall_at_10": recall_by_k[10],
                    "mrr": timing["mrr"],
                }
            )
            print(
                f"[Exp 2 | {approach.value:11s} | {label:12s}] "
                f"R@1={recall_by_k[1]:.3f} R@5={recall_by_k[5]:.3f} MRR={timing['mrr']:.3f} "
                f"Fidel@10={ann_recall_10:.3f} search={timing['search_mean_ms']:.4f}ms"
            )

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(RESULTS_DIR / "resultados_qualidade_topk.csv", quality_rows)
    _write_csv(RESULTS_DIR / "resultados_por_cenario.csv", scenario_rows_all)
    _write_csv(RESULTS_DIR / "resultados_indices_faiss.csv", index_rows)

    (RESULTS_DIR / "analise_erros_ir.json").write_text(
        json.dumps(error_reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "faiss_version": getattr(faiss, "__version__", "unknown"),
            "collection_size": len(col_ids),
            "num_reference_instances": min(args.num_instances, len(col_ids)),
            "num_external_queries": len(t_ids),
            "metrics": ["Recall@K", "MRR"],
            "repeats_timing": args.repeats,
        },
        "quality_by_topk": quality_rows,
        "quality_by_scenario": scenario_rows_all,
        "faiss_index_comparison": index_rows,
        "error_analysis": error_reports,
    }
    (RESULTS_DIR / "resumo_ir.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _plot_quality_identification(quality_rows, RESULTS_DIR / "grafico_qualidade_identificacao.png")
    _plot_scenarios(scenario_rows_all, RESULTS_DIR / "grafico_desempenho_cenarios.png")
    _plot_index_tradeoff(index_rows, RESULTS_DIR / "grafico_indices_tradeoff.png")

    print(f"\nExperimentos de identificação (RI/FAISS) concluídos! Resultados salvos em: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
