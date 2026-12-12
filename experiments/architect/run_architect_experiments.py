# Orquestrador completo do experimento de desempenho e escalabilidade do Arquiteto (Pedro Davi)

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
ARCHITECT_DIR = Path(__file__).resolve().parent
if str(ARCHITECT_DIR) not in sys.path:
    sys.path.insert(0, str(ARCHITECT_DIR))

from benchmark_scalability import percentile, run_benchmark, summarize
from ingest_zip_collection import ingest_zip


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(base_url: str, timeout_s: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout_s
    with httpx.Client(timeout=2.0) as client:
        while time.perf_counter() < deadline:
            try:
                r = client.get(f"{base_url}/api/v1/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.25)
    raise RuntimeError(f"Servidor não respondeu em {base_url} dentro de {timeout_s}s.")


def _prepare_external_queries(source_images_dir: Path, query_dir: Path, count: int = 10) -> list[Path]:
    query_dir.mkdir(parents=True, exist_ok=True)
    source_files = sorted(source_images_dir.glob("*.jpg"))[:count]
    query_paths: list[Path] = []
    for idx, src in enumerate(source_files):
        with Image.open(src) as img:
            rgb = img.convert("RGB")
            rotated = rgb.rotate(12 * ((idx % 3) + 1), resample=Image.Resampling.BICUBIC, fillcolor=(245, 245, 245))
            bright = ImageEnhance.Brightness(rotated).enhance(0.95 + 0.03 * (idx % 4))
            buf = io.BytesIO()
            bright.save(buf, format="JPEG", quality=85)
            out_path = query_dir / f"query_ext_{idx + 1:02d}.jpg"
            out_path.write_bytes(buf.getvalue())
            query_paths.append(out_path)
    return query_paths


def _index_file_size_kb(indices_dir: Path, approach: str) -> float:
    total_bytes = 0
    for suffix in (".faiss", ".meta.json"):
        p = indices_dir / f"{approach}{suffix}"
        if p.exists():
            total_bytes += p.stat().st_size
    return round(total_bytes / 1024.0, 2)


def _run_concurrency_bench(
    base_url: str,
    query_files: list[Path],
    approach: str,
    concurrency: int,
    total_requests: int = 20,
    top_k: int = 5,
) -> dict[str, Any]:
    payloads = [(qf.name, qf.read_bytes()) for qf in query_files]

    def _one_request(idx: int) -> float:
        name, data = payloads[idx % len(payloads)]
        t0 = time.perf_counter()
        with httpx.Client(timeout=120.0) as client:
            r = client.post(
                f"{base_url}/api/v1/search",
                files={"file": (name, data, "image/jpeg")},
                data={"approach": approach, "top_k": str(top_k)},
            )
            r.raise_for_status()
        return (time.perf_counter() - t0) * 1000.0

    t_start = time.perf_counter()
    if concurrency <= 1:
        latencies = [_one_request(i) for i in range(total_requests)]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            latencies = list(pool.map(_one_request, range(total_requests)))
    wall_s = time.perf_counter() - t_start

    return {
        "concurrency": concurrency,
        "requests": total_requests,
        "wall_seconds": round(wall_s, 3),
        "throughput_qps": round(total_requests / wall_s, 3) if wall_s > 0 else 0.0,
        "latency": summarize(latencies),
    }


def _generate_charts(summary: dict[str, Any], out_dir: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    volumes = [entry["n"] for entry in summary["by_volume"]]
    trad_idx_ms = [entry["indexing"]["traditional"]["total_ms"] for entry in summary["by_volume"]]
    deep_idx_ms = [entry["indexing"]["deep"]["total_ms"] for entry in summary["by_volume"]]

    # Gráfico 1: Escalabilidade da indexação em lote vs N
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=160)
    ax.plot(volumes, trad_idx_ms, marker="o", linewidth=2, color="#1f77b4", label="Tradicional (PDI 35D)")
    ax.plot(volumes, deep_idx_ms, marker="s", linewidth=2, color="#d95f02", label="Profunda (DINOv2 384D)")
    ax.set_title("Escalabilidade da Indexação em Lote por Volume da Coleção")
    ax.set_xlabel("Volume da Coleção (N imagens)")
    ax.set_ylabel("Tempo Total de Indexação (ms)")
    ax.set_xticks(volumes)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "grafico_indexacao_escalabilidade.png")
    plt.close(fig)

    # Gráfico 2: Decomposição média de latência por estágio em N=450 (top_k=5)
    full_entry = summary["by_volume"][-1]
    approaches = ["Tradicional (PDI)", "DINOv2"]
    keys = ["traditional", "deep"]
    decode_vals = [full_entry["search"][k]["5"]["decode"]["mean_ms"] for k in keys]
    extract_vals = [full_entry["search"][k]["5"]["extraction"]["mean_ms"] for k in keys]
    search_vals = [full_entry["search"][k]["5"]["search"]["mean_ms"] for k in keys]
    overhead_vals = [
        max(
            0.0,
            full_entry["search"][k]["5"]["e2e"]["mean_ms"]
            - full_entry["search"][k]["5"]["server_total"]["mean_ms"],
        )
        for k in keys
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=160)
    x = [0, 1]
    ax.bar(x, decode_vals, width=0.45, label="Decodificação (T_decode)", color="#4c78a8")
    ax.bar(x, extract_vals, width=0.45, bottom=decode_vals, label="Extração (T_extract)", color="#f58518")
    bottom_2 = [d + e for d, e in zip(decode_vals, extract_vals)]
    ax.bar(x, search_vals, width=0.45, bottom=bottom_2, label="Busca FAISS + SQLite (T_search)", color="#54a24b")
    bottom_3 = [b + s for b, s in zip(bottom_2, search_vals)]
    ax.bar(x, overhead_vals, width=0.45, bottom=bottom_3, label="Overhead HTTP/Rede", color="#b279a2")
    ax.set_title(f"Decomposição Média da Latência por Estágio (N={full_entry['n']}, top_k=5)")
    ax.set_xticks(x)
    ax.set_xticklabels(approaches)
    ax.set_ylabel("Latência Média (ms)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "grafico_latencia_estagios.png")
    plt.close(fig)

    # Gráfico 3: Throughput (QPS) Sequencial (C=1) vs Concorrente (C=4)
    conc = summary["concurrency_n450"]
    c1_qps = [conc["traditional"]["c1"]["throughput_qps"], conc["deep"]["c1"]["throughput_qps"]]
    c4_qps = [conc["traditional"]["c4"]["throughput_qps"], conc["deep"]["c4"]["throughput_qps"]]

    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=160)
    width = 0.32
    ax.bar([i - width / 2 for i in x], c1_qps, width=width, label="Sequencial (C=1)", color="#4c78a8")
    ax.bar([i + width / 2 for i in x], c4_qps, width=width, label="Concorrente (C=4)", color="#54a24b")
    ax.set_title("Vazão do Servidor (QPS) — Sequencial vs. Concorrente (N=450)")
    ax.set_xticks(x)
    ax.set_xticklabels(approaches)
    ax.set_ylabel("Consultas por Segundo (QPS)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "grafico_concorrencia_qps.png")
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = REPO_ROOT / "arquivo_folhas.zip"
    python_exe = REPO_ROOT / "backend" / ".venv" / "Scripts" / "python.exe"

    # Garante base completa (450) em data/
    ingest_zip(zip_path)

    volumes = [50, 150, 300, 450]
    top_k_values = [5, 10, 20]

    with tempfile.TemporaryDirectory(prefix="cbir_arch_exp_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        query_dir = tmp_root / "queries"
        query_files = _prepare_external_queries(REPO_ROOT / "data" / "images", query_dir, count=10)

        volume_results: list[dict[str, Any]] = []
        concurrency_results: dict[str, Any] = {}
        env_snapshot: dict[str, Any] = {}

        for n in volumes:
            if n == 450:
                data_dir = REPO_ROOT / "data"
            else:
                data_dir = tmp_root / f"data_{n}"
                ingest_zip(zip_path, data_dir=data_dir, limit=n)

            port = _free_port()
            base_url = f"http://127.0.0.1:{port}"
            env = os.environ.copy()
            env["DATA_DIR"] = str(data_dir)

            proc = subprocess.Popen(
                [
                    str(python_exe),
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--log-level",
                    "warning",
                ],
                cwd=str(REPO_ROOT / "backend"),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            try:
                _wait_for_server(base_url, timeout_s=45.0)
                with httpx.Client(timeout=600.0) as client:
                    status_before = client.get(f"{base_url}/api/v1/system/status").json()
                    if not env_snapshot:
                        env_snapshot = status_before["environment"]

                    indexing_data: dict[str, Any] = {}
                    for approach in ("traditional", "deep"):
                        idx_resp = client.post(
                            f"{base_url}/api/v1/collection/index",
                            json={"approach": approach},
                        )
                        idx_resp.raise_for_status()
                        rep = idx_resp.json()["reports"][0]
                        status_after_idx = client.get(f"{base_url}/api/v1/system/status").json()
                        rep["index_size_kb"] = _index_file_size_kb(data_dir / "indices", approach)
                        rep["rss_after_mb"] = status_after_idx["environment"]["process_rss_mb"]
                        indexing_data[approach] = rep

                search_data: dict[str, Any] = {}
                for approach in ("traditional", "deep"):
                    bench = run_benchmark(
                        base_url=base_url,
                        query_files=query_files,
                        approach=approach,
                        top_k_values=top_k_values,
                        repeats=20,
                        warmup=3,
                        output_dir=RESULTS_DIR,
                    )
                    search_data[approach] = bench["summary_by_top_k"]

                status_end = httpx.get(f"{base_url}/api/v1/system/status", timeout=10.0).json()
                volume_results.append(
                    {
                        "n": n,
                        "rss_initial_mb": status_before["environment"]["process_rss_mb"],
                        "rss_final_mb": status_end["environment"]["process_rss_mb"],
                        "indexing": indexing_data,
                        "search": search_data,
                    }
                )

                if n == 450:
                    for approach in ("traditional", "deep"):
                        c1 = _run_concurrency_bench(base_url, query_files, approach, concurrency=1, total_requests=20)
                        c4 = _run_concurrency_bench(base_url, query_files, approach, concurrency=4, total_requests=20)
                        concurrency_results[approach] = {"c1": c1, "c4": c4}
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

        # Exporta CSV consolidado de indexação e latência por volume
        csv_summary_path = RESULTS_DIR / "resultados_escalabilidade_resumo.csv"
        with csv_summary_path.open("w", newline="", encoding="utf-8") as fh:
            fieldnames = [
                "n",
                "approach",
                "idx_extraction_ms",
                "idx_faiss_ms",
                "idx_total_ms",
                "index_size_kb",
                "rss_after_idx_mb",
                "top_k",
                "qps",
                "e2e_mean_ms",
                "e2e_p50_ms",
                "e2e_p95_ms",
                "e2e_p99_ms",
                "decode_mean_ms",
                "extract_mean_ms",
                "search_mean_ms",
                "server_total_mean_ms",
            ]
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for entry in volume_results:
                for approach in ("traditional", "deep"):
                    idx = entry["indexing"][approach]
                    for k in ("5", "10", "20"):
                        s = entry["search"][approach][k]
                        writer.writerow(
                            {
                                "n": entry["n"],
                                "approach": approach,
                                "idx_extraction_ms": idx["extraction_total_ms"],
                                "idx_faiss_ms": idx["indexing_ms"],
                                "idx_total_ms": idx["total_ms"],
                                "index_size_kb": idx["index_size_kb"],
                                "rss_after_idx_mb": idx["rss_after_mb"],
                                "top_k": int(k),
                                "qps": s["throughput_qps"],
                                "e2e_mean_ms": s["e2e"]["mean_ms"],
                                "e2e_p50_ms": s["e2e"]["p50_ms"],
                                "e2e_p95_ms": s["e2e"]["p95_ms"],
                                "e2e_p99_ms": s["e2e"]["p99_ms"],
                                "decode_mean_ms": s["decode"]["mean_ms"],
                                "extract_mean_ms": s["extraction"]["mean_ms"],
                                "search_mean_ms": s["search"]["mean_ms"],
                                "server_total_mean_ms": s["server_total"]["mean_ms"],
                            }
                        )

        final_summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "environment": env_snapshot,
            "by_volume": volume_results,
            "concurrency_n450": concurrency_results,
        }
        (RESULTS_DIR / "resumo_architect.json").write_text(
            json.dumps(final_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        _generate_charts(final_summary, RESULTS_DIR)
        print("Experimentos do Arquiteto concluídos com sucesso.")


if __name__ == "__main__":
    main()
