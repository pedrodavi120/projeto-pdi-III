# Experimentos do Engenheiro de PDI (Thiago de Lima)
# Avalia: (1) qualidade visual da segmentação e (2) impacto/limites de transformações geométricas
# e de aparência na identificação exata da imagem (Top-1 e Top-5 por image_id).

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.modules.extraction.deep_dinov2 import DinoV2FeatureExtractor
from app.modules.extraction.traditional import TraditionalFeatureExtractor
from app.storage.catalog import ImageCatalog
from app.storage.file_store import ImageFileStore

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _encode_jpg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _bytes_to_rgb(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _border_color(rgb: np.ndarray) -> tuple[int, int, int]:
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
    med = np.median(border, axis=0).astype(int)
    return int(med[0]), int(med[1]), int(med[2])


def _apply_scale(rgb: np.ndarray, factor: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    new_w, new_h = max(16, int(round(w * factor))), max(16, int(round(h * factor)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)


def _apply_translation(rgb: np.ndarray, frac: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    tx, ty = int(round(w * frac)), int(round(h * frac))
    mat = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(rgb, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_border_color(rgb))


def _apply_rotation(rgb: np.ndarray, angle: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(rgb, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_border_color(rgb))


def _apply_shear(rgb: np.ndarray, factor: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    mat = np.float32([[1, factor, 0], [0, 1, 0]])
    new_w = int(round(w + abs(factor) * h))
    return cv2.warpAffine(rgb, mat, (new_w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=_border_color(rgb))


def _apply_brightness(rgb: np.ndarray, delta: int) -> np.ndarray:
    return np.clip(rgb.astype(np.int16) + delta, 0, 255).astype(np.uint8)


def _apply_contrast(rgb: np.ndarray, alpha: float) -> np.ndarray:
    centered = (rgb.astype(np.float32) - 127.5) * alpha + 127.5
    return np.clip(centered, 0, 255).astype(np.uint8)


def _apply_blur(rgb: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.GaussianBlur(rgb, (ksize, ksize), 0)


def _apply_noise(rgb: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sigma, size=rgb.shape)
    return np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _save_segmentation_examples(samples: list[tuple[str, bytes]]) -> None:
    """Gera figura comparando Imagem Original | Máscara Otsu+Morfologia | Contorno Extraído."""
    chosen = samples[:4]
    fig, axes = plt.subplots(len(chosen), 3, figsize=(9, 3 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (label_name, raw_bytes) in enumerate(chosen):
        rgb = _bytes_to_rgb(raw_bytes)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask, contour = TraditionalFeatureExtractor._segment_object(gray)
        overlay = rgb.copy()
        if contour is not None:
            cv2.drawContours(overlay, [contour], -1, (220, 30, 30), 3)

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(f"{label_name} — Original")
        axes[row_idx, 1].imshow(mask, cmap="gray")
        axes[row_idx, 1].set_title("Máscara (Otsu + Morfologia)")
        axes[row_idx, 2].imshow(overlay)
        axes[row_idx, 2].set_title("Contorno Principal")

        for col in range(3):
            axes[row_idx, col].axis("off")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "segmentacao_exemplos.png", dpi=150)
    plt.close(fig)


def _load_collection_and_vectors(
    trad: TraditionalFeatureExtractor,
    deep: DinoV2FeatureExtractor,
) -> tuple[list, ImageFileStore, np.ndarray, np.ndarray, list[str]]:
    settings = Settings.from_env()
    catalog = ImageCatalog(settings.db_path)
    file_store = ImageFileStore(
        settings.images_dir,
        max_size_bytes=settings.max_upload_size_bytes,
        allowed_formats=settings.allowed_image_formats,
    )
    records, _ = catalog.list_paginated(limit=2000, offset=0)

    cache_path = RESULTS_DIR / "collection_cache.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        if "image_ids" in data and len(data["image_ids"]) == len(records):
            return records, file_store, data["trad_mat"], data["deep_mat"], data["image_ids"].tolist()

    trad_vecs: list[np.ndarray] = []
    deep_vecs: list[np.ndarray] = []
    image_ids: list[str] = []

    for rec in records:
        raw = file_store.read_bytes(rec.stored_filename)
        trad_vecs.append(trad.extract(raw).vector)
        deep_vecs.append(deep.extract(raw).vector)
        image_ids.append(rec.id)

    trad_mat = np.vstack(trad_vecs)
    deep_mat = np.vstack(deep_vecs)
    np.savez_compressed(
        cache_path,
        trad_mat=trad_mat,
        deep_mat=deep_mat,
        image_ids=np.array(image_ids),
    )
    return records, file_store, trad_mat, deep_mat, image_ids


def _select_reference_instances(records: list, count: int = 15) -> list:
    """Seleciona 15 imagens distintas distribuídas uniformemente pela coleção."""
    if len(records) <= count:
        return records
    step = len(records) // count
    return [records[i * step] for i in range(count)]


def _plot_group(rows: list[dict], group_name: str, transforms_order: list[str], out_name: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()

    for ax, t_name in zip(axes, transforms_order):
        subset = [r for r in rows if r["transform"] == t_name]
        levels = [r["level"] for r in subset]
        trad_sim = [r["trad_cos_sim"] for r in subset]
        deep_sim = [r["deep_cos_sim"] for r in subset]

        ax.plot(levels, trad_sim, marker="o", label="Tradicional (Otsu+Hu+HSV)")
        ax.plot(levels, deep_sim, marker="s", label="Profunda (DINOv2)")
        ax.set_title(t_name)
        ax.set_ylabel("Similaridade do Cosseno")
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle(group_name, fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / out_name, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    trad = TraditionalFeatureExtractor()
    deep = DinoV2FeatureExtractor()

    print("Carregando coleção (450 imagens) e vetores de referência...")
    records, file_store, trad_mat, deep_mat, image_ids = _load_collection_and_vectors(trad, deep)
    id_to_idx = {img_id: idx for idx, img_id in enumerate(image_ids)}

    ref_records = _select_reference_instances(records, count=15)
    seg_samples = [(rec.label or rec.id[:8], file_store.read_bytes(rec.stored_filename)) for rec in ref_records[:4]]

    print("Gerando exemplos de segmentação para 4 imagens da coleção...")
    _save_segmentation_examples(seg_samples)

    # Vetores originais das 15 instâncias de referência
    orig_data = []
    for rec in ref_records:
        raw = file_store.read_bytes(rec.stored_filename)
        rgb = _bytes_to_rgb(raw)
        idx = id_to_idx[rec.id]
        orig_data.append((idx, rgb, trad_mat[idx], deep_mat[idx]))

    experiments = [
        ("Escala", "0.50x", lambda img: _apply_scale(img, 0.50)),
        ("Escala", "0.75x", lambda img: _apply_scale(img, 0.75)),
        ("Escala", "1.00x", lambda img: img),
        ("Escala", "1.25x", lambda img: _apply_scale(img, 1.25)),
        ("Escala", "1.50x", lambda img: _apply_scale(img, 1.50)),
        ("Translação", "0%", lambda img: img),
        ("Translação", "10%", lambda img: _apply_translation(img, 0.10)),
        ("Translação", "20%", lambda img: _apply_translation(img, 0.20)),
        ("Translação", "30%", lambda img: _apply_translation(img, 0.30)),
        ("Rotação", "0°", lambda img: img),
        ("Rotação", "15°", lambda img: _apply_rotation(img, 15)),
        ("Rotação", "45°", lambda img: _apply_rotation(img, 45)),
        ("Rotação", "90°", lambda img: _apply_rotation(img, 90)),
        ("Rotação", "135°", lambda img: _apply_rotation(img, 135)),
        ("Rotação", "180°", lambda img: _apply_rotation(img, 180)),
        ("Cisalhamento", "0.0", lambda img: img),
        ("Cisalhamento", "0.1", lambda img: _apply_shear(img, 0.1)),
        ("Cisalhamento", "0.2", lambda img: _apply_shear(img, 0.2)),
        ("Cisalhamento", "0.3", lambda img: _apply_shear(img, 0.3)),
        ("Cisalhamento", "0.4", lambda img: _apply_shear(img, 0.4)),
        ("Espelhamento", "Original", lambda img: img),
        ("Espelhamento", "Horizontal", lambda img: cv2.flip(img, 1)),
        ("Espelhamento", "Vertical", lambda img: cv2.flip(img, 0)),
        ("Brilho", "-60", lambda img: _apply_brightness(img, -60)),
        ("Brilho", "-30", lambda img: _apply_brightness(img, -30)),
        ("Brilho", "0", lambda img: img),
        ("Brilho", "+30", lambda img: _apply_brightness(img, 30)),
        ("Brilho", "+60", lambda img: _apply_brightness(img, 60)),
        ("Contraste", "0.50x", lambda img: _apply_contrast(img, 0.50)),
        ("Contraste", "0.75x", lambda img: _apply_contrast(img, 0.75)),
        ("Contraste", "1.00x", lambda img: img),
        ("Contraste", "1.25x", lambda img: _apply_contrast(img, 1.25)),
        ("Contraste", "1.50x", lambda img: _apply_contrast(img, 1.50)),
        ("Textura (Borramento)", "Original", lambda img: img),
        ("Textura (Borramento)", "Gauss 3x3", lambda img: _apply_blur(img, 3)),
        ("Textura (Borramento)", "Gauss 7x7", lambda img: _apply_blur(img, 7)),
        ("Textura (Borramento)", "Gauss 11x11", lambda img: _apply_blur(img, 11)),
        ("Textura (Ruído)", "Original", lambda img: img),
        ("Textura (Ruído)", "Sigma 10", lambda img: _apply_noise(img, 10.0, rng)),
        ("Textura (Ruído)", "Sigma 25", lambda img: _apply_noise(img, 25.0, rng)),
        ("Textura (Ruído)", "Sigma 40", lambda img: _apply_noise(img, 40.0, rng)),
    ]

    summary_rows: list[dict] = []
    for t_name, level, fn in experiments:
        trad_sims, deep_sims = [], []
        trad_top1, trad_top5 = 0, 0
        deep_top1, deep_top5 = 0, 0

        for target_idx, rgb, v_trad_orig, v_deep_orig in orig_data:
            transformed = fn(rgb)
            raw_t = _encode_jpg(transformed)

            v_trad_t = trad.extract(raw_t).vector
            v_deep_t = deep.extract(raw_t).vector

            trad_sims.append(float(np.dot(v_trad_orig, v_trad_t)))
            deep_sims.append(float(np.dot(v_deep_orig, v_deep_t)))

            trad_scores = trad_mat @ v_trad_t
            trad_rank = np.argsort(-trad_scores)[:5]
            if int(trad_rank[0]) == target_idx:
                trad_top1 += 1
            if target_idx in trad_rank.tolist():
                trad_top5 += 1

            deep_scores = deep_mat @ v_deep_t
            deep_rank = np.argsort(-deep_scores)[:5]
            if int(deep_rank[0]) == target_idx:
                deep_top1 += 1
            if target_idx in deep_rank.tolist():
                deep_top5 += 1

        n_q = len(orig_data)
        row = {
            "transform": t_name,
            "level": level,
            "trad_cos_sim": round(float(np.mean(trad_sims)), 4),
            "trad_cos_std": round(float(np.std(trad_sims)), 4),
            "trad_top1_acc": round(100.0 * trad_top1 / n_q, 1),
            "trad_top5_acc": round(100.0 * trad_top5 / n_q, 1),
            "deep_cos_sim": round(float(np.mean(deep_sims)), 4),
            "deep_cos_std": round(float(np.std(deep_sims)), 4),
            "deep_top1_acc": round(100.0 * deep_top1 / n_q, 1),
            "deep_top5_acc": round(100.0 * deep_top5 / n_q, 1),
        }
        summary_rows.append(row)
        print(
            f"[{t_name} | {level}] "
            f"Trad sim={row['trad_cos_sim']:.3f} (Top1={row['trad_top1_acc']}%, Top5={row['trad_top5_acc']}%) | "
            f"DINOv2 sim={row['deep_cos_sim']:.3f} (Top1={row['deep_top1_acc']}%, Top5={row['deep_top5_acc']}%)"
        )

    csv_path = RESULTS_DIR / "resultados_transformacoes.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = RESULTS_DIR / "resumo_pdi.json"
    json_path.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    _plot_group(
        summary_rows,
        "Influência das Transformações Geométricas (Tradicional vs. DINOv2)",
        ["Escala", "Translação", "Rotação", "Cisalhamento"],
        "grafico_geometricas.png",
    )
    _plot_group(
        summary_rows,
        "Influência das Alterações de Aparência (Tradicional vs. DINOv2)",
        ["Brilho", "Contraste", "Textura (Borramento)", "Textura (Ruído)"],
        "grafico_aparencia.png",
    )

    print(f"\nExperimentos de identificação concluídos! Arquivos salvos em: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
