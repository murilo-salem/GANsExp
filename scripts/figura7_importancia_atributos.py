"""MDA fora do treino para os regressores estritos Real+Sintético de R5.

Reconstrói cada regressor com a seleção registrada e os atributos em cache.
Permuta uma coluna por vez nas seis parcelas do bloco externo. Os resultados
são descritivos e não devem ser interpretados como efeito causal de uma banda.
"""
from pathlib import Path
import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from milho_experiment.temporal import build_records, build_season_records
from milho_experiment.pipeline.stage_06_datasets.stage6_features_ortho import parcel_features
from milho_experiment.pipeline.stage_08_scenarios.stage12_temporal_gan_value import _model_searches

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("FIGURES_OUT", ROOT / "artifacts/analysis/temporal_visual_comparison"))
STAGE4 = Path(os.environ.get('ABC_FIGURES_STAGE4',ROOT / "artifacts/archive/legacy/pipeline/stage4_2324"))
TABLE = Path(os.environ.get('ABC_FIGURES_TABLE',ROOT / "data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx"))
RUNS = {target: ROOT / f"artifacts/runs/2324_strict_gan_regression_{suffix}/results"
        for target, suffix in (("Biomassa", "e2000"), ("Produtividade", "productivity_e2000"))}
SEEDS = (7, 11, 23)
SCENARIO = "augment_hybrid"


def vector(cache_dir: Path, blocks: list[int], seed: int, fid: int, kind: str) -> np.ndarray:
    stem = "blocks" + "-".join(map(str, sorted(blocks))) + f"_s{seed}_e2000"
    manifest = json.loads((cache_dir / f"{stem}.json").read_text())
    if fid in manifest["train_fids"]:
        raise AssertionError(f"A GAN viu a parcela {fid}: {stem}")
    with np.load(cache_dir / f"{stem}.npz", allow_pickle=False) as data:
        return data[f"{fid}_{kind}"].copy()


def category(name: str) -> str:
    if name.startswith("glcm"):
        return "Textura GLCM"
    if name in {"NDVI", "NDRE", "SAVI", "CIrededge"}:
        return "Índice de vegetação"
    if name.startswith("spec_"):
        return "Resumo espectral R/RE/NIR"
    return "Estrutura vegetal"


def main() -> None:
    records = build_season_records(STAGE4, TABLE, "R5", season=os.environ.get('ABC_FIGURES_SEASON','2324'))
    names = sorted(parcel_features(np.ones((16, 16, 3), dtype=np.float32)))
    rows = []
    checks = []
    choice_path = os.environ.get("FIGURES_CHOICES")
    choices = pd.read_csv(choice_path) if choice_path else None
    for target, run in RUNS.items():
        for seed in SEEDS:
            for outer in range(1, 5):
                if choices is not None:
                    selected_run = ROOT / choices.loc[(choices.target == target) & (choices.outer_block == outer), "source"].iloc[0]
                else:
                    selected_run = run
                cache = selected_run / "features"
                observed = pd.read_csv(selected_run / "oof_predictions.csv")
                train = [r for r in records if r.block != outer]
                test = [r for r in records if r.block == outer]
                train_blocks = sorted({r.block for r in train})
                real_train = np.stack([vector(cache, [b for b in train_blocks if b != r.block],
                                              seed, r.fid, "T") for r in train])
                synth_train = np.stack([vector(cache, [b for b in train_blocks if b != r.block],
                                               seed, r.fid, "S") for r in train])
                x_train = np.concatenate([real_train, synth_train])
                y = np.array([r.target(target) for r in train])
                y_train = np.tile(y, 2)
                x_test = np.stack([vector(cache, train_blocks, seed, r.fid, "T") for r in test])
                y_test = np.array([r.target(target) for r in test])
                details = json.loads((selected_run / f"selection_strict_{SCENARIO}_o{outer}_s{seed}.json").read_text())
                candidates = {name: estimator for name, estimator, _ in
                              _model_searches(seed + outer, x_train.shape[1], len(x_train))}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = clone(candidates[details["model"]]).set_params(**details["params"])
                    model.fit(x_train, y_train)
                baseline = np.asarray(model.predict(x_test)).ravel()
                expected = observed[(observed.arm == "strict") & (observed.scenario == SCENARIO)
                                    & (observed.seed == seed) & (observed.outer_block == outer)]
                expected = expected.set_index("fid").loc[[r.fid for r in test], "prediction"].to_numpy()
                np.testing.assert_allclose(baseline, expected, rtol=1e-5, atol=1e-3)
                checks.append(dict(target=target, seed=seed, outer_block=outer,
                                   max_prediction_difference=float(np.max(np.abs(baseline-expected)))))
                base_mse = float(np.mean((y_test-baseline)**2))
                selected = model.named_steps["select"].get_support()
                for j, name in enumerate(names):
                    effects = []
                    for repeat in range(10 if selected[j] else 0):
                        rng = np.random.default_rng(7000 + seed*100 + outer*1000 + j*31 + repeat)
                        shuffled = x_test.copy()
                        shuffled[:, j] = shuffled[rng.permutation(len(test)), j]
                        pred = np.asarray(model.predict(shuffled)).ravel()
                        effects.append(float(np.mean((y_test-pred)**2) - base_mse))
                    rows.append(dict(target=target, attribute=name, category=category(name),
                                     seed=seed, outer_block=outer,
                                     delta_mse=float(np.mean(effects)) if effects else 0.0,
                                     selected=int(selected[j])))
    details = pd.DataFrame(rows)
    details.to_csv(OUT / "figura7_mda_por_fold.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "figura7_reconstrucao_modelos.csv", index=False)
    summary = details.groupby(["target", "attribute", "category"], as_index=False).agg(
        delta_mse=("delta_mse", "mean"), selection_frequency=("selected", "mean"))
    for target in RUNS:
        y = np.array([r.target(target) for r in records])
        summary.loc[summary.target.eq(target), "delta_r2"] = (
            summary.loc[summary.target.eq(target), "delta_mse"] / np.mean((y-y.mean())**2))
    summary.to_csv(OUT / "figura7_importancia_mda.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), layout="constrained")
    palette = {"Textura GLCM": "#8b5cf6", "Índice de vegetação": "#0f766e",
               "Resumo espectral R/RE/NIR": "#2563eb", "Estrutura vegetal": "#a16207"}
    for ax, target in zip(axes, RUNS):
        part = summary[summary.target == target].nlargest(12, "delta_r2").sort_values("delta_r2")
        ax.barh(part.attribute, part.delta_r2, color=[palette[c] for c in part.category])
        ax.axvline(0, color="#334155", lw=.8)
        ax.set_title(target)
        ax.set_xlabel("Queda média de R² ao permutar o atributo")
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Figura 7 · Importância dos atributos na regressão agronômica", fontsize=14, weight="bold")
    correction_note = os.environ.get("FIGURES_CORRECTION_NOTE", "")
    fig.text(.5, -.15 if correction_note else -.075, "R5 · protocolo estrito · treino real + sintético; teste externo real · 4 blocos × 3 sementes\n"
             "Variantes escolhidas na validação interna; MDA descritiva, 10 permutações por atributo e fold. Blue e Green ausentes."
             + ("\n" + correction_note if correction_note else ""),
             ha="center", fontsize=9)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"figura7_importancia_atributos.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
