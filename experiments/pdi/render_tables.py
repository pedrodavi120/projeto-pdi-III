# Gera imagens das Tabelas 1 e 2 em estilo ABNT a partir de resumo_pdi.json

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def render_table(filtered_rows: list[dict], title: str, out_path: Path) -> None:
    headers = [
        "Transformação",
        "Nível",
        "Trad.\n(Sim.)",
        "Trad.\n(Top-1)",
        "Trad.\n(Top-5)",
        "DINOv2\n(Sim.)",
        "DINOv2\n(Top-1)",
        "DINOv2\n(Top-5)",
    ]
    cell_text = []
    for r in filtered_rows:
        is_ref = r["transform"] == "Escala" and r["level"] == "1.00x"
        t = "Referência" if is_ref else r["transform"]
        lvl = "Original" if is_ref else r["level"]
        cell_text.append(
            [
                t,
                lvl,
                f"{r['trad_cos_sim']:.3f}".replace(".", ","),
                f"{r['trad_top1_acc']:.1f}%".replace(".", ","),
                f"{r['trad_top5_acc']:.1f}%".replace(".", ","),
                f"{r['deep_cos_sim']:.3f}".replace(".", ","),
                f"{r['deep_top1_acc']:.1f}%".replace(".", ","),
                f"{r['deep_top5_acc']:.1f}%".replace(".", ","),
            ]
        )

    n_rows = len(cell_text) + 1
    fig_h = max(3.5, 0.34 * n_rows + 0.9)
    fig, ax = plt.subplots(figsize=(9.8, fig_h))
    ax.axis("off")

    table = ax.table(
        cellText=cell_text,
        colLabels=headers,
        loc="center",
        cellLoc="center",
        colWidths=[0.23, 0.13, 0.105, 0.105, 0.105, 0.105, 0.11, 0.11],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.0)
    table.scale(1, 1.4)

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_linewidth(0)
        cell.set_facecolor("#ffffff")
        if row_idx == 0:
            cell.set_text_props(weight="bold", color="#111111")
            cell.visible_edges = "TB"
            cell.set_linewidth(1.2)
            cell.set_edgecolor("#111111")
            cell.set_facecolor("#f3f4f6")
        elif row_idx == len(cell_text):
            cell.visible_edges = "B"
            cell.set_linewidth(1.2)
            cell.set_edgecolor("#111111")
        else:
            cell.visible_edges = "B"
            cell.set_linewidth(0.4)
            cell.set_edgecolor("#d1d5db")

        if col_idx in (0, 1) and row_idx > 0:
            cell.set_text_props(ha="left")

    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=12, color="#111111")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    rows = json.loads((RESULTS_DIR / "resumo_pdi.json").read_text(encoding="utf-8"))

    geom_set = {"Escala", "Translação", "Rotação", "Espelhamento", "Cisalhamento"}
    geom_rows = [
        r
        for r in rows
        if r["transform"] in geom_set
        and not (
            r["transform"] in {"Translação", "Rotação", "Cisalhamento", "Espelhamento"}
            and r["level"] in {"0%", "0°", "0.0", "Original"}
        )
    ]
    render_table(
        geom_rows,
        "Tabela 1 – Identificação nas transformações geométricas (Similaridade, Top-1 e Top-5)",
        RESULTS_DIR / "tabela_geometricas.png",
    )

    app_set = {"Brilho", "Contraste", "Textura (Borramento)", "Textura (Ruído)"}
    app_rows = [
        r
        for r in rows
        if r["transform"] in app_set and r["level"] not in {"0", "1.00x", "Original"}
    ]
    render_table(
        app_rows,
        "Tabela 2 – Identificação nas alterações de aparência (Similaridade, Top-1 e Top-5)",
        RESULTS_DIR / "tabela_aparencia.png",
    )
    print("OK: tabelas geradas")


if __name__ == "__main__":
    main()
