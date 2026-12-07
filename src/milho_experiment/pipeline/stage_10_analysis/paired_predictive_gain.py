"""Figure 5: paired OOF error contributions and global ΔR² uncertainty.

A single observation has no R². The plotted contribution is
n * (squared_error_real - squared_error_hybrid) / SST, whose mean is ΔR².
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from milho_experiment.temporal import paired_stratified_bootstrap_delta


BASELINE = "augment_real"
CANDIDATE = "augment_hybrid"
HORIZONS = ("V13", "R5")
TARGETS = ("Biomassa", "Produtividade")
SEEDS = {7, 11, 23}
COLORS = ("#2563eb", "#0f766e", "#d97706", "#9333ea")


def pair_predictions(raw: pd.DataFrame, rs_mode: str) -> pd.DataFrame:
    """Validate the reference design before averaging seeds and pairing plots."""
    columns = ["horizon", "target", "rs_mode", "scenario", "seed", "fid",
               "outer_block", "y", "prediction"]
    if not set(columns).issubset(raw):
        raise ValueError(f"Colunas obrigatórias: {columns}")
    frame = raw.loc[
        raw.horizon.isin(HORIZONS) & raw.target.isin(TARGETS)
        & raw.scenario.isin([BASELINE, CANDIDATE]) & raw.rs_mode.eq(rs_mode), columns
    ].copy()
    if frame.isna().any().any() or not np.isfinite(frame[["y", "prediction"]]).all().all():
        raise ValueError("Dados ausentes ou não finitos.")
    identity = ["horizon", "target", "scenario", "seed", "fid"]
    if frame.duplicated(identity).any():
        raise ValueError("Predições OOF duplicadas.")
    for horizon in HORIZONS:
        for target in TARGETS:
            reference = None
            for scenario in (BASELINE, CANDIDATE):
                group = frame.loc[frame.horizon.eq(horizon) & frame.target.eq(target)
                                  & frame.scenario.eq(scenario)]
                if set(group.seed) != SEEDS or len(group) != 72:
                    raise ValueError(f"Esperadas 24 parcelas × 3 sementes: {horizon}/{target}/{scenario}.")
                if not group.groupby("fid")[["y", "outer_block"]].nunique().eq(1).all().all():
                    raise ValueError("Alvo ou bloco inconsistente entre sementes.")
                for _, per_seed in group.groupby("seed"):
                    if per_seed.groupby("outer_block").size().to_dict() != {1: 6, 2: 6, 3: 6, 4: 6}:
                        raise ValueError("Folds externos incompletos.")
                current = group[["fid", "outer_block", "y"]].drop_duplicates().sort_values("fid").reset_index(drop=True)
                if reference is not None and not current.equals(reference):
                    raise ValueError("Cenários sem pareamento exato de parcela, bloco e alvo.")
                reference = current
    # Stable blocks across targets/horizons; labels themselves need not match.
    if not frame.groupby("fid").outer_block.nunique().eq(1).all():
        raise ValueError("A mesma parcela aparece em blocos distintos.")
    keys = ["horizon", "target", "fid", "outer_block", "y"]
    ensemble = frame.groupby(keys + ["scenario"], as_index=False).prediction.mean()
    paired = ensemble.pivot(index=keys, columns="scenario", values="prediction").reset_index()
    paired.columns.name = None
    return paired.sort_values(["horizon", "target", "outer_block", "fid"]).reset_index(drop=True)


def summarize(paired: pd.DataFrame, n_bootstrap: int = 10_000):
    contributions, summaries, folds = [], [], []
    for (horizon, target), group in paired.groupby(["horizon", "target"]):
        group = group.copy()
        y = group.y.to_numpy()
        sst = float(np.sum((y - y.mean()) ** 2))
        if sst <= 0:
            raise ValueError("R² indefinido: alvo constante.")
        group["error2_real"] = (group.y - group[BASELINE]) ** 2
        group["error2_hybrid"] = (group.y - group[CANDIDATE]) ** 2
        group["paired_error_reduction"] = group.error2_real - group.error2_hybrid
        group["contribution_delta_r2"] = group.paired_error_reduction / sst
        group["scaled_contribution_delta_r2"] = len(group) * group.contribution_delta_r2
        real_r2 = float(r2_score(y, group[BASELINE]))
        hybrid_r2 = float(r2_score(y, group[CANDIDATE]))
        delta = hybrid_r2 - real_r2
        np.testing.assert_allclose(group.scaled_contribution_delta_r2.mean(), delta, atol=1e-12)
        lo, hi = paired_stratified_bootstrap_delta(
            y, group[BASELINE], group[CANDIDATE], group.outer_block,
            n_bootstrap=n_bootstrap, seed=2026)
        summaries.append({
            "horizon": horizon, "target": target, "n": len(group),
            "r2_real": real_r2, "r2_hybrid": hybrid_r2, "delta_r2": delta,
            "ci95_low": lo, "ci95_high": hi,
            "n_improved": int(group.paired_error_reduction.gt(0).sum()),
            "n_worse": int(group.paired_error_reduction.lt(0).sum()),
            "n_tied": int(group.paired_error_reduction.eq(0).sum()),
            "improvement_supported": bool(delta > 0 and lo > 0),
        })
        for block, fold in group.groupby("outer_block"):
            # R² within each six-plot fold has its own denominator; it is not
            # an individual-plot R² and its mean need not equal the global R².
            fold_sst = float(np.sum((fold.y - fold.y.mean()) ** 2))
            folds.append({"horizon": horizon, "target": target, "outer_block": block,
                          "n": len(fold), "delta_r2_fold": (
                              float(fold.paired_error_reduction.sum() / fold_sst)
                              if fold_sst > 0 else np.nan),
                          "contribution_global_delta_r2": float(fold.contribution_delta_r2.sum())})
        contributions.append(group)
    return pd.concat(contributions, ignore_index=True), pd.DataFrame(summaries), pd.DataFrame(folds)


def draw(contributions, summary):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for row, target in enumerate(TARGETS):
        for col, horizon in enumerate(HORIZONS):
            ax = axes[row, col]
            group = contributions.loc[contributions.horizon.eq(horizon) & contributions.target.eq(target)]
            stats = summary.loc[summary.horizon.eq(horizon) & summary.target.eq(target)].iloc[0]
            for block, color in zip(range(1, 5), COLORS):
                points = group.loc[group.outer_block.eq(block)].sort_values("fid")
                values = points.scaled_contribution_delta_r2.to_numpy()
                if np.ptp(values) > 0:
                    violin = ax.violinplot(values, positions=[block], widths=.65,
                                           showextrema=False, bw_method=.5)
                    for body in violin["bodies"]:
                        body.set_facecolor(color)
                        body.set_alpha(.15)
                # Deterministic jitter, not extra observations or repeated seeds.
                jitter = np.random.default_rng(2026 + block).uniform(-.17, .17, len(points))
                ax.scatter(block + jitter, values, color=color, s=32,
                           edgecolor="white", linewidth=.5, zorder=3)
            # Draw interval and point separately: percentile intervals need not
            # contain the point estimate in every possible dataset.
            ax.vlines(5, stats.ci95_low, stats.ci95_high, color="#111827", lw=2)
            ax.scatter(5, stats.delta_r2, marker="D", color="#111827", s=45, zorder=4)
            ax.axhline(0, color="#475569", lw=1, ls="--")
            ax.set_xticks(range(1, 6), ["Bloco 1", "Bloco 2", "Bloco 3", "Bloco 4", "ΔR² global\nIC95%"])
            ax.set_xlim(.5, 5.55)
            ax.set_title(f'{"Biomassa aérea" if target == "Biomassa" else target} — {horizon}', loc="left", weight="bold")
            ax.set_ylabel("Contribuição pareada escalada ao ΔR²")
            ax.text(.02, .98, f'ΔR² = {stats.delta_r2:+.3f}  [{stats.ci95_low:+.3f}; {stats.ci95_high:+.3f}]\n'
                    f'{stats.n_improved}/24 parcelas com menor erro quadrático',
                    transform=ax.transAxes, va="top", fontsize=9,
                    bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none"})
            ax.margins(y=.25)
            ax.grid(axis="y", alpha=.18)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Figura 5 — Distribuição do ganho preditivo pareado por parcela\n"
                 "Real + sintético versus real • predições OOF médias de 3 sementes", fontsize=14)
    fig.supxlabel("Cada ponto = uma parcela; média dos 24 pontos = ΔR² global.\n"
                  "IC95%: 10.000 reamostragens pareadas dentro de cada bloco; sem retreino.", fontsize=10)
    return fig


def run(result_dir: Path, out: Path, rs_mode: str = "rs_puro"):
    source = result_dir / "oof_predictions.csv"
    source_bytes = source.read_bytes()
    paired = pair_predictions(pd.read_csv(source), rs_mode)
    contributions, summary, folds = summarize(paired)
    out.mkdir(parents=True, exist_ok=True)
    contributions.to_csv(out / "figura5_contribuicoes_por_parcela.csv", index=False)
    summary.to_csv(out / "figura5_resumo.csv", index=False)
    folds.to_csv(out / "figura5_delta_r2_por_fold.csv", index=False)
    fig = draw(contributions, summary)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(out / f"figura5_ganho_pareado.{extension}", dpi=300, bbox_inches="tight")
    meta_path = result_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    provenance = {
        "source": str(source.resolve()), "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "rs_mode": rs_mode, "baseline": BASELINE, "candidate": CANDIDATE,
        "run_metadata": meta, "seeds_averaged": sorted(SEEDS),
        "point_definition": "n*((y-pred_real)^2-(y-pred_hybrid)^2)/sum((y-mean(y))^2)",
        "point_mean": "R2_hybrid - R2_real; individual points are not individual R2 scores",
        "bootstrap": {"unit": "paired plots within each outer block", "n": 10000,
                      "seed": 2026, "interval": "percentile 2.5%, 97.5%", "refit": False},
        "validation": "4 outer blocks of 6 plots; grouped internal model selection in source pipeline",
        "limits": ["OOF identities and pairing checked; prediction tables cannot certify absence of leakage.",
                   "Intervals condition on fitted OOF predictions and four observed blocks; not new-block uncertainty.",
                   "Synthetic features are cross-fitted before downstream inner CV; this alone does not establish strict nesting of the entire GAN-regressor chain."],
    }
    (out / "figura5_proveniencia.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    return fig, summary, folds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=Path("artifacts/runs/2324_temporal_gan_value/results"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/analysis/temporal_visual_comparison"))
    parser.add_argument("--rs-mode", choices=("rs_puro", "rs_dose"), default="rs_puro")
    args = parser.parse_args()
    figure, summary, _ = run(args.result_dir, args.out, args.rs_mode)
    print(summary.to_string(index=False))
    plt.close(figure)
