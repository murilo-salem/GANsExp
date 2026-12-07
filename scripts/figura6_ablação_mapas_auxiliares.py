"""Figura 6: ablação pareada dos mapas auxiliares da Pix2Pix temporal.

Sem CSV, desenha apenas um placeholder. Com CSV, exige os dois braços para
cada combinação de alvo agronômico e métrica; não estima números ausentes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/analysis/temporal_visual_comparison"
METRICS = {"r2": "R² externo", "ssim": "SSIM da imagem R5"}
ARMS = ("sem_mapas", "com_mapas")
COLORS = ("#64748b", "#0f766e")
REQUIRED = {"target", "metric", "arm", "value", "n_plots", "protocol_id"}


def read_results(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"Colunas ausentes: {sorted(missing)}")
    if data.empty:
        raise ValueError("CSV sem resultados; use --placeholder para gerar o modelo vazio")
    if set(data.metric) != set(METRICS) or set(data.arm) != set(ARMS):
        raise ValueError("Métricas exigidas: r2, ssim; braços: sem_mapas, com_mapas")
    if data.duplicated(["target", "metric", "arm"]).any():
        raise ValueError("Há combinações target/metric/arm duplicadas")
    if data["protocol_id"].nunique() != 1 or data["n_plots"].nunique() != 1:
        raise ValueError("Use o mesmo protocolo e número de parcelas nos dois braços")
    targets = sorted(data.target.unique())
    expected = {(t, m, a) for t in targets for m in METRICS for a in ARMS}
    observed = set(data[["target", "metric", "arm"]].itertuples(index=False, name=None))
    if observed != expected:
        raise ValueError(f"Combinações ausentes: {sorted(expected - observed)}")
    if not np.isfinite(pd.to_numeric(data.value, errors="coerce")).all():
        raise ValueError("Todos os valores devem ser numéricos e finitos")
    if not data.loc[data.metric.eq("ssim"), "value"].between(-1, 1).all():
        raise ValueError("SSIM deve estar entre -1 e 1")
    for col in ("ci_low", "ci_high"):
        if col in data and data[col].notna().any():
            if data[col].isna().any():
                raise ValueError("Intervalos de confiança incompletos")
    return data


def draw(data: pd.DataFrame | None, output: Path) -> None:
    targets = sorted(data.target.unique()) if data is not None else ["Biomassa", "Produtividade"]
    fig, axes = plt.subplots(len(targets), 2, figsize=(10, 3.8 * len(targets)),
                             squeeze=False, layout="constrained")
    for i, target in enumerate(targets):
        for j, (metric, title) in enumerate(METRICS.items()):
            ax = axes[i, j]
            ax.set_title(f"{target} · {title}", fontsize=11)
            ax.set_xticks([0, 1], ["Sem mapas", "Com mapas"])
            ax.grid(axis="y", alpha=.18)
            ax.set_axisbelow(True)
            if data is None:
                ax.set_ylim(0, 1)
                ax.set_yticks([])
                ax.text(.5, .5, "DADOS PENDENTES\nAblação pareada não executada",
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=11, color="#475569", weight="bold")
                continue
            subset = data[(data.target == target) & (data.metric == metric)].set_index("arm")
            values = [float(subset.loc[arm, "value"]) for arm in ARMS]
            bars = ax.bar([0, 1], values, color=COLORS, width=.55)
            ax.bar_label(bars, fmt="%.3f", padding=3)
            if {"ci_low", "ci_high"} <= set(subset):
                lows = [float(subset.loc[a, "ci_low"]) for a in ARMS]
                highs = [float(subset.loc[a, "ci_high"]) for a in ARMS]
                ax.errorbar([0, 1], values,
                            yerr=[np.array(values)-lows, np.array(highs)-values],
                            fmt="none", color="#111827", capsize=4)
            ax.axhline(0, color="#334155", lw=.8)
            ax.margins(y=.15)
            ax.set_ylabel(title)
    fig.suptitle("Figura 6 · Impacto dos mapas auxiliares na GAN temporal", fontsize=14, weight="bold")
    note = ("PLACEHOLDER — nenhum resultado científico apresentado" if data is None else
            f"Mesmo protocolo nos dois braços · n = {int(data.n_plots.iloc[0])} parcelas · "
            f"protocolo: {data.protocol_id.iloc[0]}")
    fig.supxlabel(note, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(output.with_suffix(f".{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="CSV com R² e SSIM dos dois braços")
    group.add_argument("--placeholder", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT / "figura6_ablação_mapas_auxiliares")
    args = parser.parse_args()
    draw(read_results(args.input) if args.input else None, args.output)


if __name__ == "__main__":
    main()
