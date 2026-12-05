# Benchmark HTTP de latência e escalabilidade (salva CSV e JSON em results/)

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (p / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "count": float(len(ordered)),
        "mean_ms": round(statistics.mean(ordered), 3),
        "stdev_ms": round(statistics.stdev(ordered), 3) if len(ordered) > 1 else 0.0,
        "min_ms": round(ordered[0], 3),
        "p50_ms": round(percentile(ordered, 50), 3),
        "p95_ms": round(percentile(ordered, 95), 3),
        "p99_ms": round(percentile(ordered, 99), 3),
        "max_ms": round(ordered[-1], 3),
    }


def collect_query_files(query_dir: Path) -> list[Path]:
    files = [
        p
        for p in sorted(query_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(
            f"Nenhuma imagem encontrada em '{query_dir}'. Formatos aceitos: {sorted(IMAGE_EXTENSIONS)}"
        )
    return files


def run_benchmark(
    *,
    base_url: str,
    query_files: list[Path],
    approach: str,
    top_k_values: list[int],
    repeats: int,
    warmup: int,
    output_dir: Path,
) -> dict[str, Any]:
    base = base_url.rstrip("/")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    with httpx.Client(timeout=120.0) as client:
        status_resp = client.get(f"{base}/api/v1/system/status")
        status_resp.raise_for_status()
        system_status = status_resp.json()

        # Warm-up descartado das estatísticas
        for i in range(warmup):
            qf = query_files[i % len(query_files)]
            resp = client.post(
                f"{base}/api/v1/search",
                files={"file": (qf.name, qf.read_bytes(), "application/octet-stream")},
                data={"approach": approach, "top_k": str(top_k_values[0])},
            )
            if resp.status_code == 501:
                raise RuntimeError(
                    f"Abordagem '{approach}' ainda não implementada no servidor (HTTP 501): {resp.text}"
                )
            resp.raise_for_status()

        raw_rows: list[dict[str, Any]] = []
        summary_by_k: dict[str, Any] = {}

        for top_k in top_k_values:
            e2e_list: list[float] = []
            decode_list: list[float] = []
            extract_list: list[float] = []
            search_list: list[float] = []
            server_total_list: list[float] = []

            t_block_start = time.perf_counter()
            for rep in range(repeats):
                qf = query_files[rep % len(query_files)]
                raw_bytes = qf.read_bytes()

                t0 = time.perf_counter()
                resp = client.post(
                    f"{base}/api/v1/search",
                    files={"file": (qf.name, raw_bytes, "application/octet-stream")},
                    data={"approach": approach, "top_k": str(top_k)},
                )
                e2e_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"Falha na consulta (HTTP {resp.status_code}): {resp.text}"
                    )

                payload = resp.json()
                tel = payload["telemetry"]

                e2e_list.append(e2e_ms)
                decode_list.append(float(tel["decode_ms"]))
                extract_list.append(float(tel["extraction_ms"]))
                search_list.append(float(tel["search_ms"]))
                server_total_list.append(float(tel["total_ms"]))

                raw_rows.append(
                    {
                        "repetition": rep + 1,
                        "query_file": qf.name,
                        "approach": approach,
                        "top_k": top_k,
                        "collection_size": payload["collection_size"],
                        "indexed_count": payload["indexed_count"],
                        "e2e_ms": round(e2e_ms, 3),
                        "decode_ms": tel["decode_ms"],
                        "extraction_ms": tel["extraction_ms"],
                        "search_ms": tel["search_ms"],
                        "server_total_ms": tel["total_ms"],
                        "network_overhead_ms": round(e2e_ms - float(tel["total_ms"]), 3),
                    }
                )

            block_seconds = time.perf_counter() - t_block_start
            qps = repeats / block_seconds if block_seconds > 0 else 0.0

            summary_by_k[str(top_k)] = {
                "throughput_qps": round(qps, 3),
                "e2e": summarize(e2e_list),
                "decode": summarize(decode_list),
                "extraction": summarize(extract_list),
                "search": summarize(search_list),
                "server_total": summarize(server_total_list),
            }

        status_after = client.get(f"{base}/api/v1/system/status").json()

    csv_path = output_dir / f"benchmark_{approach}_{timestamp}.csv"
    json_path = output_dir / f"benchmark_{approach}_{timestamp}.json"

    if raw_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)

    report = {
        "timestamp_utc": timestamp,
        "approach": approach,
        "repeats_per_top_k": repeats,
        "warmup_runs": warmup,
        "system_status_before": system_status,
        "system_status_after": status_after,
        "summary_by_top_k": summary_by_k,
        "csv_file": str(csv_path),
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark de escalabilidade e latência da arquitetura CBIR."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--query-dir", required=True, type=Path)
    parser.add_argument("--approach", choices=["traditional", "deep"], required=True)
    parser.add_argument("--top-k", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    args = parser.parse_args()

    query_files = collect_query_files(args.query_dir)
    report = run_benchmark(
        base_url=args.base_url,
        query_files=query_files,
        approach=args.approach,
        top_k_values=args.top_k,
        repeats=args.repeats,
        warmup=args.warmup,
        output_dir=args.output_dir,
    )
    print(json.dumps(report["summary_by_top_k"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
