#!/usr/bin/env python3
"""Run and assemble the staged, strict temporal Pix2Pix ablation.

Each variant has its own cache. Variant selection is made independently inside
each outer block from its three training blocks' strict inner-CV scores.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from milho_experiment.pipeline.stage_08_scenarios import strict_gan_regression as strict
from milho_experiment.temporal import paired_stratified_bootstrap_delta


TARGETS = ("Biomassa", "Produtividade")
VARIANTS = {
    "robust": ("vanilla", 1),
    "hinge": ("hinge", 1),
    "lsgan": ("lsgan", 1),
    "multiscale_vanilla": ("vanilla", 2),
    "multiscale_hinge": ("hinge", 2),
    "multiscale_lsgan": ("lsgan", 2),
}


def run_path(root: Path, variant: str, target: str) -> Path:
    return root / variant / target.lower()


def baseline_path(args, target: str) -> Path:
    if target == "CHL_total":
        return args.baseline_chlorophyll
    return args.baseline_biomass if target == "Biomassa" else args.baseline_productivity


def inner_score(path: Path, outer: int) -> float:
    values = []
    for seed in (7, 11, 23):
        selection = path / f"selection_strict_augment_hybrid_o{outer}_s{seed}.json"
        if not selection.is_file():
            raise FileNotFoundError(f"Seleção interna ausente: {selection}")
        values.append(float(json.loads(selection.read_text())["inner_r2"]))
    return float(np.mean(values))


def choose_for_outer(args, target: str, outer: int, *, stage: str):
    baseline = baseline_path(args, target)
    robust = run_path(args.out, "robust", target)
    first = max(("baseline", "robust"), key=lambda name: inner_score(
        baseline if name == "baseline" else robust, outer))
    if first == "baseline" or stage == "robust":
        return first
    second = max(("robust", "hinge", "lsgan"), key=lambda name: inner_score(
        run_path(args.out, name, target), outer))
    if stage == "loss":
        return second
    multi = "multiscale_" + ("vanilla" if second == "robust" else second)
    multi_path = run_path(args.out, multi, target)
    if multi_path.joinpath("completion.json").is_file() and inner_score(multi_path, outer) > inner_score(
            run_path(args.out, second, target), outer):
        return multi
    return second


def run_variant(args, variant: str):
    mode, scales = VARIANTS[variant]
    for target in getattr(args, "targets", TARGETS):
        out = run_path(args.out, variant, target)
        if (out / "completion.json").is_file():
            if target == "Biomassa" and not (out / "image_metrics_external.csv").is_file():
                collect_external_diagnostics(out)
            print(f"COMPLETE {variant} {target}: {out}", flush=True)
            continue
        options = ["--out", str(out), "--target", target, "--epochs", "2000",
                   "--seeds", "7", "11", "23", "--gan-variant", "--gan-mode", mode,
                   "--diffaugment", "--feature-matching", "--discriminator-scales", str(scales),
                   "--lambda-fm", "10", "--n-jobs", str(args.n_jobs),
                   "--device", args.device]
        if getattr(args, 'season', '2324') != '2324' or target == "CHL_total":
            options += ['--season', args.season, '--stage4', str(args.stage4),
                        '--table', str(args.table), '--strict-only']
        if target == "Produtividade":
            options += ["--reuse-gan-run", str(run_path(args.out, variant, "Biomassa"))]
        options += ["--reference", str(getattr(args, "reference_chlorophyll", args.reference_biomass) if target == "CHL_total" else (args.reference_biomass if target == "Biomassa" else args.reference_productivity))]
        print(f"RUN {variant} {target}: {out}", flush=True)
        strict.run(strict.parser().parse_args(options))
        if target == "Biomassa":
            collect_external_diagnostics(out)


def collect_external_diagnostics(out: Path):
    """Keep only the GAN outputs for the held-out outer block in image summaries."""
    feature_dir = out / "features"
    image_frames, attribute_frames, costs = [], [], []
    for image_path in feature_dir.glob("image_blocks*_s*_e2000.csv"):
        key = image_path.stem.removeprefix("image_")
        block_part = key.split("_s", 1)[0].removeprefix("blocks")
        if len(block_part.split("-")) != 3:
            continue
        image_frames.append(pd.read_csv(image_path))
        attribute_frames.append(pd.read_csv(feature_dir / f"attributes_{key}.csv"))
        import torch
        payload = torch.load(feature_dir / f"{key}.pth", map_location="cpu", weights_only=True)
        costs.append({"cache_key": key, "seed": payload["seed"],
                      "duration_seconds": payload["duration_seconds"], "epochs": payload["epochs"]})
    if len(image_frames) != 12:
        raise ValueError(f"Esperados 12 modelos externos para métricas de imagem em {out}; encontrados {len(image_frames)}")
    pd.concat(image_frames, ignore_index=True).to_csv(out / "image_metrics_external.csv", index=False)
    pd.concat(attribute_frames, ignore_index=True).to_csv(out / "attribute_agreement_external.csv", index=False)
    pd.DataFrame(costs).to_csv(out / "training_cost_external.csv", index=False)


def assemble(args, stage: str):
    args.out.mkdir(parents=True, exist_ok=True)
    all_choices = []
    all_predictions = []
    all_summary = []
    for target in getattr(args, "targets", TARGETS):
        for outer in (1, 2, 3, 4):
            chosen = choose_for_outer(args, target, outer, stage=stage)
            path = baseline_path(args, target) if chosen == "baseline" else run_path(args.out, chosen, target)
            frame = pd.read_csv(path / "oof_predictions.csv")
            frame = frame.loc[frame.arm.eq("strict") & frame.outer_block.eq(outer)].copy()
            identity = json.loads((path / "experiment.json").read_text())
            n_test = sum(block == outer for block in identity['labelled_blocks'].values()) if target == 'CHL_total' else 6
            expected = 3 * 3 * n_test
            if len(frame) != expected:
                raise ValueError(f"Predições OOF incompletas: {path}, bloco {outer}")
            frame["target"] = target
            frame["chosen_variant"] = chosen
            all_predictions.append(frame)
            all_choices.append({"target": target, "outer_block": outer, "chosen_variant": chosen,
                                "inner_r2": inner_score(path, outer), "source": str(path)})
        predictions = pd.concat([part for part in all_predictions if part.target.iloc[0] == target])
        if predictions.duplicated(["seed", "fid", "scenario"]).any():
            raise AssertionError("Predições duplicadas após escolha por bloco")
        ensemble = predictions.groupby(["fid", "outer_block", "y", "scenario"], as_index=False).prediction.mean()
        wide = ensemble.pivot(index=["fid", "outer_block", "y"], columns="scenario", values="prediction").reset_index()
        for scenario in strict.SCENARIOS:
            pred = wide[scenario]
            all_summary.append({"target": target, "scenario": scenario, "n": len(wide),
                                "r2": float(r2_score(wide.y, pred)),
                                "rmse": float(np.sqrt(mean_squared_error(wide.y, pred))),
                                "mae": float(mean_absolute_error(wide.y, pred))})
        low, high = paired_stratified_bootstrap_delta(
            wide.y, wide.augment_real, wide.augment_hybrid, wide.outer_block)
        all_summary.append({"target": target, "scenario": "hybrid_minus_real", "n": len(wide),
                            "r2": float(r2_score(wide.y, wide.augment_hybrid) -
                                        r2_score(wide.y, wide.augment_real)),
                            "ci95_low": low, "ci95_high": high})
    pd.DataFrame(all_choices).to_csv(args.out / f"choices_{stage}.csv", index=False)
    pd.concat(all_predictions).to_csv(args.out / f"oof_selected_{stage}.csv", index=False)
    pd.DataFrame(all_summary).to_csv(args.out / f"summary_{stage}.csv", index=False)
    print(pd.DataFrame(all_summary).to_string(index=False), flush=True)


def main():
    faulthandler.enable()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["robust", "loss", "multiscale", "report", "all"])
    ap.add_argument("--out", type=Path, default=Path("artifacts/runs/2324_pix2pix_ablation"))
    ap.add_argument("--baseline-biomass", type=Path,
                    default=Path("artifacts/runs/2324_strict_gan_regression_e2000/results"))
    ap.add_argument("--baseline-productivity", type=Path,
                    default=Path("artifacts/runs/2324_strict_gan_regression_productivity_e2000/results"))
    ap.add_argument("--reference-biomass", type=Path,
                    default=Path("artifacts/runs/2324_temporal_gan_value/results"))
    ap.add_argument("--reference-productivity", type=Path,
                    default=Path("artifacts/runs/2324_temporal_gan_value/results"))
    ap.add_argument("--targets", nargs="+", choices=["Biomassa", "Produtividade", "CHL_total"], default=list(TARGETS))
    ap.add_argument("--baseline-chlorophyll", type=Path)
    ap.add_argument("--reference-chlorophyll", type=Path)
    ap.add_argument("--device", default="auto")
    ap.add_argument('--season', choices=['2324','2223'], default='2324')
    ap.add_argument('--stage4', type=Path)
    ap.add_argument('--table', type=Path)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--wait-for-service", default=None,
                    help="aguarda o término deste serviço systemd antes de iniciar treinos de GPU")
    args = ap.parse_args()
    if args.wait_for_service:
        while subprocess.run(["systemctl", "--user", "is-active", "--quiet", args.wait_for_service],
                             check=False).returncode == 0:
            print(f"WAIT {args.wait_for_service}", flush=True)
            time.sleep(60)
    if args.stage == "all":
        run_variant(args, "robust")
        assemble(args, "robust")
        for variant in ("hinge", "lsgan"):
            run_variant(args, variant)
        assemble(args, "loss")
        required = {"multiscale_" + ("vanilla" if choice == "robust" else choice)
                    for target in args.targets for outer in (1, 2, 3, 4)
                    if (choice := choose_for_outer(args, target, outer, stage="loss")) != "baseline"}
        for variant in sorted(required):
            run_variant(args, variant)
        assemble(args, "multiscale")
        return
    if args.stage == "robust":
        run_variant(args, "robust")
        assemble(args, "robust")
    elif args.stage == "loss":
        if not run_path(args.out, "robust", "Biomassa").joinpath("completion.json").is_file():
            raise RuntimeError("Execute a etapa robust primeiro.")
        for variant in ("hinge", "lsgan"):
            run_variant(args, variant)
        assemble(args, "loss")
    elif args.stage == "multiscale":
        required = {"multiscale_" + ("vanilla" if choice == "robust" else choice)
                    for target in args.targets for outer in (1, 2, 3, 4)
                    if (choice := choose_for_outer(args, target, outer, stage="loss")) != "baseline"}
        for variant in sorted(required):
            run_variant(args, variant)
        assemble(args, "multiscale")
    else:
        assemble(args, "multiscale")


if __name__ == "__main__":
    main()
