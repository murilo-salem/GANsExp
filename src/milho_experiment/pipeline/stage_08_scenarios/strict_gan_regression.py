"""Matched old/strict regression experiment with fold-local GAN features.

The controlled experiment fixes RRENIR channels before fitting. It isolates
downstream selection for biomass or productivity in R5 without repeating
the channel search. Both arms share outer features, GAN weights and search grid.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from joblib import Parallel, delayed

from milho_experiment.temporal import (assert_disjoint, build_records, build_season_records,
                                      crop_records, paired_stratified_bootstrap_delta)
from . import stage12_temporal_gan_value as original


SCENARIOS = ("augment_real", "augment_synthetic", "augment_hybrid")


def ssim_11(real, fake, valid):
    """Masked per-channel SSIM with an 11-pixel Gaussian window."""
    from scipy.ndimage import gaussian_filter

    blur = lambda array: gaussian_filter(array.astype(np.float64), sigma=(1.5, 1.5, 0),
                                         truncate=10 / 3)
    mean_real, mean_fake = blur(real), blur(fake)
    var_real = np.maximum(blur(real * real) - mean_real * mean_real, 0)
    var_fake = np.maximum(blur(fake * fake) - mean_fake * mean_fake, 0)
    covariance = blur(real * fake) - mean_real * mean_fake
    c1, c2 = .01 ** 2, .03 ** 2
    values = ((2 * mean_real * mean_fake + c1) * (2 * covariance + c2) /
              ((mean_real ** 2 + mean_fake ** 2 + c1) * (var_real + var_fake + c2)))
    return float(values[valid].mean())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def reuse_gan_features(source, out, identity):
    """Reuse image-only models across agronomic targets, after checking inputs."""
    source, out = Path(source).resolve(), Path(out)
    saved = json.loads((source / "experiment.json").read_text())
    for key in ("input_sha256", "table_sha256", "horizon", "aux_names", "epochs", "seeds", "batch_size"):
        if saved[key] != identity[key]:
            raise ValueError(f"Treinos incompatíveis para reutilização: {key}")
    if saved.get("gan_variant") != identity.get("gan_variant"):
        raise ValueError("Treinos incompatíveis para reutilização: gan_variant")
    if saved.get('target_feature_policy') != identity.get('target_feature_policy'):
        raise ValueError('Treinos incompatíveis para reutilização: target_feature_policy')
    if not (source / "completion.json").is_file():
        raise ValueError("A execução de origem ainda não foi concluída.")
    destination = out / "features"
    destination.mkdir(parents=True, exist_ok=True)
    reused = []
    for seed in identity["seeds"]:
        manifests = [p for p in (source / "features").glob(f"blocks*_s{seed}_e{identity['epochs']}.json")
                     if not p.name.endswith(".checkpoint.json")]
        if len(manifests) != 14:
            raise ValueError(f"Esperados 14 modelos completos na origem, semente {seed}.")
        for manifest in manifests:
            metadata = json.loads(manifest.read_text())
            if metadata["aux_names"] or metadata["horizon"] != "R5" or metadata["epochs"] != identity["epochs"]:
                raise ValueError(f"Configuração GAN incompatível: {manifest}")
            for suffix in (".json", ".checkpoint.json", ".pth", ".npz"):
                path = manifest.with_suffix(suffix)
                target = destination / path.name
                if not path.is_file():
                    raise ValueError(f"Artefato necessário ausente: {path}")
                if not target.exists():
                    if suffix == ".pth":
                        # Weights are immutable; feature data and manifests get
                        # independent copies in the new experiment directory.
                        try:
                            os.link(path, target)
                        except OSError:
                            shutil.copy2(path, target)
                    else:
                        shutil.copy2(path, target)
            reused.append(manifest.stem)
    write_json(out / "reuse_provenance.json", {"source": str(source), "source_target": saved["target"],
        "target": identity["target"], "n_models": len(reused), "models": reused,
        "reason": "GAN and image features do not use the agronomic target label; image inputs and all GAN settings match."})
    print(f"REUSED {len(reused)} complete GANs from {source}", flush=True)


def historical_channel_choices(reference, target):
    path = Path(reference) / "channel_selection.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    final = frame.is_final.astype(str).str.lower().eq("true")
    rows = frame.loc[frame.horizon.eq("R5") & frame.target.eq(target) & final]
    return {str(int(row.outer_block)): ("" if pd.isna(row.selected) else str(row.selected))
            for row in rows.itertuples(index=False)}


class FoldFeatures:
    """Every persisted feature records the exact GAN training identities."""

    def __init__(self, records, out, *, epochs, seed, device, batch_size=4, gan_variant=None):
        self.records, self.out = records, Path(out)
        self.epochs, self.seed, self.device = epochs, seed, device
        self.gan_variant = gan_variant
        self.batch_size = batch_size
        self.audit = []
        self.memory = {}
        self.out.mkdir(parents=True, exist_ok=True)

    def evaluation(self, train, validation):
        blocks = "-".join(map(str, sorted({r.block for r in train})))
        lock_path = self.out / f"blocks{blocks}_s{self.seed}_e{self.epochs}.lock"
        with lock_path.open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            return self._evaluation_unlocked(train, validation)

    def _evaluation_unlocked(self, train, validation):
        assert_disjoint(train, validation)
        train_ids = sorted(r.fid for r in train)
        blocks = sorted({r.block for r in train})
        identity = {"train_fids": train_ids, "train_blocks": blocks,
                    "epochs": self.epochs, "seed": self.seed,
                    "aux_names": [], "horizon": "R5", "schema": 1}
        if any(getattr(r, 'members', ()) for r in train):
            identity['crop_train_fids'] = sorted(r.fid for r in crop_records(train))
            identity['target_feature_policy'] = getattr(train[0],'target_feature_policy',None)
        elif getattr(train[0], 'target_feature_policy', None):
            identity['target_feature_policy'] = train[0].target_feature_policy
        if self.gan_variant is not None:
            identity["gan_variant"] = self.gan_variant.manifest()
        key = "blocks" + "-".join(map(str, blocks)) + f"_s{self.seed}_e{self.epochs}"
        prefix = self.out / key
        manifest = prefix.with_suffix(".json")
        cache = prefix.with_suffix(".npz")
        if key not in self.memory:
            if cache.is_file():
                saved = json.loads(manifest.read_text())
                if saved != identity:
                    raise ValueError(f"Cache de features com identidade incompatível: {prefix}")
                with np.load(cache, allow_pickle=False) as data:
                    self.memory[key] = {int(fid): {kind: data[f"{fid}_{kind}"] for kind in ("H", "T", "S")}
                                        for fid in data["fids"]}
            else:
                checkpoint = prefix.with_suffix(".pth")
                checkpoint_manifest = prefix.with_suffix(".checkpoint.json")
                if checkpoint.is_file() and (not checkpoint_manifest.is_file()
                        or json.loads(checkpoint_manifest.read_text()) != identity):
                    raise ValueError(f"Checkpoint sem proveniência compatível: {checkpoint}")
                started = time.monotonic()

                def progress(epoch, total):
                    if epoch == 1 or epoch % 100 == 0 or epoch == total:
                        elapsed = time.monotonic() - started
                        status = {"utc": datetime.now(timezone.utc).isoformat(), "model": key,
                                  "epoch": epoch, "epochs": total, "elapsed_seconds": elapsed,
                                  "eta_seconds": elapsed / epoch * (total - epoch), "phase": "training"}
                        write_json(self.out.parent / "gan_progress.json", status)
                        write_json(self.out.parent / f"gan_progress_s{self.seed}.json", status)
                        print(json.dumps(status), flush=True)

                print(f"GAN QUEUED {key}: treino={train_ids}", flush=True)
                write_json(self.out.parent / f"gan_progress_s{self.seed}.json", {
                    "utc": datetime.now(timezone.utc).isoformat(), "model": key,
                    "epoch": 0, "epochs": self.epochs, "phase": "waiting_for_gpu"})
                write_json(checkpoint_manifest, identity)
                excluded = [r for r in self.records if r.fid not in set(train_ids)]
                # Serialize CUDA work across seed workers. A native libcuda
                # HtoD-copy crash was observed with concurrent GPU processes.
                # This changes scheduling only, not training or scoring.
                with (self.out / "gpu_training.lock").open("a") as gpu_lock:
                    fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_EX)
                    started = time.monotonic()
                    generator = original.train_gan(
                        train, (), epochs=self.epochs, seed=self.seed, batch_size=self.batch_size,
                        device=self.device, checkpoint=checkpoint, progress_callback=progress,
                        gan_variant=self.gan_variant)
                    fakes = original.generate(generator, excluded, (), self.device)
                    del generator
                    if str(self.device).startswith("cuda"):
                        import torch
                        torch.cuda.synchronize(self.device)
                        torch.cuda.empty_cache()
                bundle = original.feature_bundle(excluded, fakes)
                if self.gan_variant is not None:
                    import torch
                    from milho_experiment.temporal import load_record
                    image_rows = []
                    attribute_rows = []
                    for record in excluded:
                        diagnostics = []
                        for member in crop_records([record]):
                            _, real = load_record(member)
                            fake = fakes[member.fid]
                            valid = np.any(real > 1e-6, axis=-1)
                            dot = np.sum(real[valid] * fake[valid], axis=-1)
                            norms = np.linalg.norm(real[valid], axis=-1) * np.linalg.norm(fake[valid], axis=-1)
                            sam = np.arccos(np.clip(dot / np.maximum(norms, 1e-8), -1, 1))
                            diagnostics.append([float(np.abs(real[valid]-fake[valid]).mean()),
                                ssim_11(real,fake,valid),float(sam.mean()),original._glcm_feature_error(real,fake)])
                        values = np.mean(diagnostics,axis=0)
                        image_rows.append({"cache_key": key, "seed": self.seed, "fid": record.fid,
                                           "l1_masked": float(values[0]), "ssim": float(values[1]),
                                           "sam_radians": float(values[2]), "glcm_feature_mae": float(values[3])})
                        for index,name in enumerate(sorted(original.parcel_features(real))):
                            attribute_rows.append({"cache_key": key, "seed": self.seed,
                                                   "fid": record.fid, "attribute": name,
                                                   "real": float(bundle[record.fid]['T'][index]),
                                                   "synthetic": float(bundle[record.fid]['S'][index])})
                    pd.DataFrame(image_rows).to_csv(self.out / f"image_{key}.csv", index=False)
                    pd.DataFrame(attribute_rows).to_csv(self.out / f"attributes_{key}.csv", index=False)
                    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    pd.DataFrame(payload["history"]).assign(cache_key=key, seed=self.seed).to_csv(
                        self.out / f"training_{key}.csv", index=False)
                arrays = {f"{fid}_{kind}": vector for fid, values in bundle.items()
                          for kind, vector in values.items()}
                np.savez_compressed(cache, fids=np.array(sorted(bundle)), **arrays)
                write_json(manifest, identity)
                self.memory[key] = bundle
                write_json(self.out.parent / f"gan_progress_s{self.seed}.json", {
                    "utc": datetime.now(timezone.utc).isoformat(), "model": key,
                    "epoch": self.epochs, "epochs": self.epochs, "phase": "complete"})
        result = {r.fid: self.memory[key][r.fid] for r in validation}
        if set(train_ids) & set(result):
            raise AssertionError("GAN viu parcela de avaliação")
        self.audit.append({**identity, "evaluation_fids": sorted(result), "cache_key": key})
        return result

    def crossfit(self, records):
        result = {}
        for block in sorted({r.block for r in records}):
            train = [r for r in records if r.block != block]
            validation = [r for r in records if r.block == block]
            if not train:
                raise ValueError("Cross-fitting por bloco requer dois blocos de treino.")
            result.update(self.evaluation(train, validation))
        return result


def training_matrix(records, bundle, scenario, target):
    matrix, y, groups, _ = original.scenario_matrices(
        scenario, records, records, bundle, bundle, target, include_dose=False)
    return matrix, y, groups


def strict_folds(records, features, scenario, target, audit):
    """No GAN contributing to either side may see the validation block."""
    result = []
    for block in sorted({r.block for r in records}):
        train = [r for r in records if r.block != block]
        validation = [r for r in records if r.block == block]
        assert_disjoint(train, validation)
        first_call = len(features.audit)
        train_bundle = features.crossfit(train)
        val_bundle = features.evaluation(train, validation)
        sources = features.audit[first_call:]
        allowed = {r.fid for r in train}
        for source in sources:
            if not set(source["train_fids"]) <= allowed:
                raise AssertionError("GAN interna acessou parcela fora do treino do regressor")
        x_train, y_train, _ = training_matrix(train, train_bundle, scenario, target)
        x_val, y_val, _ = training_matrix(validation, val_bundle, scenario, target)
        # Preserve old GridSearchCV scoring semantics: synthetic-only validation
        # for synthetic training, both twins for hybrid training. External test
        # uses the real target in all augmentation scenarios, just as before.
        result.append((x_train, y_train, x_val, y_val))
        audit.append({"validation_block": block,
                      "regression_train_fids": sorted(r.fid for r in train),
                      "validation_fids": sorted(r.fid for r in validation),
                      "allowed_gan_train_fids": sorted(r.fid for r in train),
                      "scenario": scenario, "gan_sources": sources})
    return result


def candidate_score(name, estimator, params, folds):
    scores = []
    warning_count = 0
    try:
        for x_train, y_train, x_val, y_val in folds:
            with warnings.catch_warnings(record=True) as caught:
                fitted = clone(estimator).set_params(**params).fit(x_train, y_train)
                scores.append(float(r2_score(y_val, np.asarray(fitted.predict(x_val)).ravel())))
                warning_count += len(caught)
        score = float(np.mean(scores)) if np.isfinite(scores).all() else -np.inf
        return name, params, score, scores, warning_count, None
    except (ValueError, FloatingPointError) as error:
        return name, params, -np.inf, scores, warning_count, repr(error)


def select_regression(x_train, y_train, folds, *, seed, n_jobs):
    searches = list(original._model_searches(seed, x_train.shape[1], len(x_train)))
    tasks = [(name, estimator, params) for name, estimator, grid in searches
             for params in ParameterGrid(grid)]
    scores = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(candidate_score)(name, estimator, params, folds) for name, estimator, params in tasks)
    best = max(range(len(scores)), key=lambda i: scores[i][2])
    name, params, score, fold_scores, warning_count, error = scores[best]
    if not np.isfinite(score):
        raise RuntimeError(f"Nenhum regressor válido: {scores}")
    estimator = next(est for model_name, est, _ in searches if model_name == name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = clone(estimator).set_params(**params).fit(x_train, y_train)
    return fitted, {"model": name, "params": params, "inner_r2": score,
                    "inner_fold_r2": fold_scores, "warning_count": warning_count,
                    "candidate_scores": [dict(model=s[0], params=s[1], mean_r2=s[2] if np.isfinite(s[2]) else None,
                                              fold_r2=s[3], warning_count=s[4], error=s[5]) for s in scores]}


def metrics(frame):
    return {"r2": float(r2_score(frame.y, frame.prediction)),
            "rmse": float(np.sqrt(mean_squared_error(frame.y, frame.prediction))),
            "mae": float(mean_absolute_error(frame.y, frame.prediction))}


def report(out, reference):
    target = json.loads((out / "experiment.json").read_text())["target"]
    predictions = pd.read_csv(out / "oof_predictions.csv")
    ensemble = predictions.groupby(["arm", "scenario", "fid", "outer_block", "y"], as_index=False).prediction.mean()
    ensemble.to_csv(out / "oof_predictions_ensemble.csv", index=False)
    if json.loads((out / 'experiment.json').read_text()).get('strict_only'):
        summary = [dict(arm=arm, scenario=scenario, n=len(part), **metrics(part))
                   for (arm, scenario), part in ensemble.groupby(['arm', 'scenario'])]
        wide = ensemble.pivot(index=['fid', 'outer_block', 'y'], columns='scenario', values='prediction').reset_index()
        lo, hi = paired_stratified_bootstrap_delta(wide.y, wide.augment_real, wide.augment_hybrid, wide.outer_block)
        contrasts = [dict(arm='strict', contrast='hybrid_minus_real',
                         delta_r2=r2_score(wide.y, wide.augment_hybrid)-r2_score(wide.y, wide.augment_real),
                         ci95_low=lo, ci95_high=hi)]
        pd.DataFrame(summary).to_csv(out / 'metrics_comparison.csv', index=False)
        pd.DataFrame(contrasts).to_csv(out / 'contrasts.csv', index=False)
        return pd.DataFrame(summary), pd.DataFrame(contrasts)
    summary = []
    contrasts = []
    for arm, group in ensemble.groupby("arm"):
        for scenario, part in group.groupby("scenario"):
            summary.append({"arm": arm, "scenario": scenario, "n": len(part), **metrics(part)})
        wide = group.pivot(index=["fid", "outer_block", "y"], columns="scenario", values="prediction").reset_index()
        lo, hi = paired_stratified_bootstrap_delta(wide.y, wide.augment_real, wide.augment_hybrid, wide.outer_block)
        contrasts.append({"arm": arm, "contrast": "hybrid_minus_real",
                          "delta_r2": r2_score(wide.y, wide.augment_hybrid) - r2_score(wide.y, wide.augment_real),
                          "ci95_low": lo, "ci95_high": hi})
    historical = pd.read_csv(reference / "metrics.csv")
    historical = historical.loc[historical.horizon.eq("R5") & historical.target.eq(target)
                                & historical.rs_mode.eq("rs_puro") & historical.scenario.isin(SCENARIOS)]
    for row in historical.itertuples(index=False):
        summary.append({"arm": "historical_200_epochs", "scenario": row.scenario,
                        "n": row.n, "r2": row.r2, "rmse": row.rmse, "mae": row.mae})
    historical_contrasts = pd.read_csv(reference / "contrasts.csv")
    historical_gain = historical_contrasts.loc[
        historical_contrasts.horizon.eq("R5") & historical_contrasts.target.eq(target)
        & historical_contrasts.rs_mode.eq("rs_puro")
        & historical_contrasts.contrast.eq("augment_hybrid_vs_real")]
    if len(historical_gain) != 1:
        raise AssertionError(f"Contraste histórico de {target}/R5 ausente ou duplicado.")
    row = historical_gain.iloc[0]
    contrasts.append({"arm": "historical_200_epochs", "contrast": "hybrid_minus_real",
                      "delta_r2": float(row.delta_r2), "ci95_low": float(row.delta_r2_lo),
                      "ci95_high": float(row.delta_r2_hi)})
    # Direct paired effect of the correction, keeping 2000-epoch outer features identical.
    for scenario in SCENARIOS:
        group = ensemble.loc[ensemble.scenario.eq(scenario)]
        wide = group.pivot(index=["fid", "outer_block", "y"], columns="arm", values="prediction").reset_index()
        lo, hi = paired_stratified_bootstrap_delta(wide.y, wide.legacy, wide.strict, wide.outer_block)
        contrasts.append({"arm": scenario, "contrast": "strict_minus_legacy_matched_epochs",
                          "delta_r2": r2_score(wide.y, wide.strict) - r2_score(wide.y, wide.legacy),
                          "ci95_low": lo, "ci95_high": hi})
    pd.DataFrame(summary).to_csv(out / "metrics_comparison.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out / "contrasts.csv", index=False)
    return pd.DataFrame(summary), pd.DataFrame(contrasts)


def verify_isolation(out):
    """Verify persisted memberships, not only a diagram of the intended splits."""
    out = Path(out)
    experiment = json.loads((out / "experiment.json").read_text())
    epochs = experiment["epochs"]
    rows, internal = [], []
    for path in sorted(out.glob("split_audit_*.json")):
        stem = path.stem
        scenario = next(s for s in SCENARIOS if f"_{s}_" in stem)
        outer, seed = (int(part[1:]) for part in stem.rsplit("_", 2)[-2:])
        for entry in json.loads(path.read_text()):
            allowed = set(entry["regression_train_fids"])
            validation = set(entry["validation_fids"])
            outer_train = allowed | validation
            manifests = []
            for feature_path in (out / "features").glob(f"blocks*_s{seed}_e{epochs}.json"):
                if feature_path.name.endswith(".checkpoint.json"):
                    continue
                manifests.append((feature_path, json.loads(feature_path.read_text())))
            # Two GANs for cross-fitted inner training features; one for validation.
            strict_sources = [(p, m) for p, m in manifests if set(m["train_fids"]) <= allowed]
            if len(strict_sources) != 3:
                raise AssertionError(f"Esperadas três fontes GAN internas: {path}, {entry}")
            actual_sources = entry["gan_sources"]
            if {s["cache_key"] for s in actual_sources} != {p.stem for p, _ in strict_sources}:
                raise AssertionError("Fontes efetivamente usadas divergem dos treinos internos permitidos.")
            metadata_by_key = {p.stem: m for p, m in strict_sources}
            for source in actual_sources:
                if source["train_fids"] != metadata_by_key[source["cache_key"]]["train_fids"]:
                    raise AssertionError("Fonte efetiva e manifesto têm identidades distintas.")
                if set(source["train_fids"]) & validation:
                    raise AssertionError("Fonte efetivamente usada contém parcela da validação.")
            for feature_path, metadata in strict_sources:
                if not feature_path.with_suffix(".npz").is_file():
                    raise AssertionError(f"Features ausentes: {feature_path}")
                overlap = set(metadata["train_fids"]) & validation
                if overlap:
                    raise AssertionError(f"Vazamento interno: {overlap}")
            legacy_sources = [(p, m) for p, m in manifests
                              if len(m["train_blocks"]) == 2 and set(m["train_fids"]) < outer_train
                              and validation <= set(m["train_fids"])]
            if len(legacy_sources) != 2:
                raise AssertionError("Fontes do método antigo não identificadas")
            for arm, sources in (("strict", strict_sources), ("legacy", legacy_sources)):
                overlap = set().union(*(set(m["train_fids"]) & validation for _, m in sources))
                rows.append({"arm": arm, "scenario": scenario, "outer_block": outer, "seed": seed,
                             "inner_validation_block": entry["validation_block"],
                             "n_validation_plots_in_upstream_gan_training": len(overlap) if scenario != "augment_real" else 0,
                             "uses_synthetic_features": scenario != "augment_real"})
    for path in sorted(out.glob("selection_*.json")):
        details = json.loads(path.read_text())
        arm = "legacy" if path.name.startswith("selection_legacy_") else "strict"
        scenario = next(s for s in SCENARIOS if f"_{s}_" in path.name)
        outer, seed = (int(part[1:]) for part in path.stem.rsplit("_", 2)[-2:])
        internal.append({"arm": arm, "scenario": scenario, "outer_block": outer, "seed": seed,
                         "selected_model": details["model"], "selected_params": json.dumps(details["params"]),
                         "inner_r2": details["inner_r2"]})
    audit = pd.DataFrame(rows)
    if not len(audit) or audit.loc[audit.arm.eq("strict"), "n_validation_plots_in_upstream_gan_training"].ne(0).any():
        raise AssertionError("Auditoria estrita ausente ou reprovada")
    audit.to_csv(out / "leakage_audit.csv", index=False)
    pd.DataFrame(internal).to_csv(out / "internal_metrics.csv", index=False)
    return audit, pd.DataFrame(internal)


def write_report(out, reference, destination):
    """Publish a complete comparison only after all paired OOF results exist."""
    import matplotlib.pyplot as plt

    out, reference, destination = Path(out), Path(reference), Path(destination)
    experiment = json.loads((out / "experiment.json").read_text())
    target = experiment["target"]
    channel_choices = historical_channel_choices(reference, target)
    channel_match = channel_choices == {str(block): "" for block in range(1, 5)}
    completion = json.loads((out / "completion.json").read_text())
    if completion["seeds"] != [7, 11, 23] or completion["epochs"] != 2000:
        raise ValueError("O relatório final exige 2.000 épocas e as três sementes.")
    summary, contrasts = report(out, reference)
    audit, internal = verify_isolation(out)
    checkpoints = verify_completed_gans(out)
    if len(checkpoints) != 42:
        raise AssertionError("Esperados 42 treinos GAN completos de 2.000 épocas.")
    expected = 2 * 3 * 3 * 4 * 3
    if len(audit) != expected or len(internal) != 2 * 3 * 3 * 4:
        raise AssertionError("Auditoria ou seleção interna incompleta.")
    destination.mkdir(parents=True, exist_ok=True)
    checkpoints.to_csv(destination / "checkpoint_audit.csv", index=False)
    for filename in ("metrics_comparison.csv", "contrasts.csv", "oof_predictions.csv",
                     "oof_predictions_ensemble.csv", "internal_metrics.csv", "leakage_audit.csv",
                     "experiment.json", "completion.json"):
        shutil.copy2(out / filename, destination / filename)
    if (out / "reuse_provenance.json").is_file():
        shutil.copy2(out / "reuse_provenance.json", destination / "reuse_provenance.json")
    internal_summary = internal.groupby(["arm", "scenario"], as_index=False).inner_r2.agg(["mean", "min", "max"])
    internal_summary.to_csv(destination / "internal_metrics_summary.csv", index=False)
    ensemble = pd.read_csv(out / "oof_predictions_ensemble.csv")
    change_rows = []
    for scenario, group in ensemble.groupby("scenario"):
        wide = group.pivot(index=["fid", "outer_block", "y"], columns="arm", values="prediction").reset_index()
        y = wide.y.to_numpy()
        difference = ((y - wide.legacy) ** 2 - (y - wide.strict) ** 2)
        scaled = len(y) * difference / np.sum((y - y.mean()) ** 2)
        change_rows.extend(dict(scenario=scenario, fid=int(fid), outer_block=int(block),
                                scaled_contribution=float(value))
                           for fid, block, value in zip(wide.fid, wide.outer_block, scaled))
    changes = pd.DataFrame(change_rows)
    changes.to_csv(destination / "correction_contributions.csv", index=False)
    labels = {"augment_real": "Real", "augment_synthetic": "Sintético", "augment_hybrid": "Real + sintético"}
    arms = ("historical_200_epochs", "legacy", "strict")
    arm_labels = ("Histórico · 200 épocas", "Antigo · 2.000 épocas", "Corrigido · 2.000 épocas")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    positions = np.arange(3)
    for offset, (arm, label, color) in enumerate(zip(arms, arm_labels, ("#94a3b8", "#d97706", "#0f766e"))):
        data = summary.loc[summary.arm.eq(arm)].set_index("scenario").loc[list(SCENARIOS)]
        bars = axes[0].bar(positions + (offset - 1) * .24, data.r2, width=.24, label=label, color=color)
        axes[0].bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    axes[0].set_xticks(positions, [labels[s] for s in SCENARIOS])
    axes[0].set_ylabel("R² OOF — 24 parcelas")
    axes[0].set_title("Desempenho externo")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].margins(y=.2)
    for index, scenario in enumerate(SCENARIOS):
        data = changes.loc[changes.scenario.eq(scenario)]
        x = index + np.random.default_rng(2026).uniform(-.18, .18, len(data))
        axes[1].scatter(x, data.scaled_contribution, s=23, alpha=.8,
                        c=[("#2563eb", "#0f766e", "#d97706", "#9333ea")[b - 1] for b in data.outer_block])
        stat = contrasts.loc[contrasts.arm.eq(scenario) & contrasts.contrast.eq("strict_minus_legacy_matched_epochs")].iloc[0]
        axes[1].vlines(index + .3, stat.ci95_low, stat.ci95_high, color="black")
        axes[1].scatter(index + .3, stat.delta_r2, marker="D", color="black", s=25)
    axes[1].set_xticks(positions, [labels[s] for s in SCENARIOS])
    axes[1].set_ylabel("Contribuição pareada escalada ao ΔR²")
    axes[1].set_title("Efeito da correção · mesmas 2.000 épocas")
    for ax in axes:
        ax.axhline(0, color="#475569", lw=.8, ls="--")
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle(f"{target} em R5 · rs_puro · média das predições de três sementes")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(destination / f"comparacao_regressao.{extension}", dpi=250, bbox_inches="tight")
    plt.close(fig)

    lines = ["# Teste da regressão com isolamento interno da GAN", "",
             f"Experimento completo: {target} em R5, modo rs_puro, 24 parcelas em quatro blocos externos, "
             "sementes 7, 11 e 23, 2.000 épocas por GAN. Canais RRENIR fixados antes do teste; "
             + ("essa configuração coincide com todos os folds históricos desse alvo em R5. " if channel_match else
                f"o histórico usou canais diferentes em alguns folds: {channel_choices}. ") +
             "Não foi repetida a seleção de canais e não foram testados os demais alvos/horizontes.", "",
             "## Métricas externas", "",
             "| Método | Cenário | R² | RMSE | MAE |", "|---|---|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        method = arm_labels[arms.index(row.arm)]
        lines.append(f"| {method} | {labels[row.scenario]} | {row.r2:.6f} | {row.rmse:.3f} | {row.mae:.3f} |")
    lines += ["", "O braço antigo e o corrigido a 2.000 épocas usam exatamente os mesmos pesos, "
              "atributos externos, sementes e grades de regressão. A correção altera apenas os "
              "atributos fornecidos à seleção interna: as GANs são ajustadas sem o bloco interno "
              "de validação, inclusive as GANs que produzem os exemplos sintéticos de treino. "
              "As versões real e sintética da mesma parcela permanecem no mesmo grupo.", "",
              "## Contrastes pareados", "", "| Contraste | Cenário/método | ΔR² | IC95% |",
              "|---|---|---:|---|"]
    for row in contrasts.itertuples(index=False):
        lines.append(f"| {row.contrast} | {row.arm} | {row.delta_r2:+.6f} | [{row.ci95_low:+.6f}; {row.ci95_high:+.6f}] |")
    strict_hybrid = summary.loc[summary.arm.eq("strict") & summary.scenario.eq("augment_hybrid")].iloc[0]
    strict_gain = contrasts.loc[contrasts.arm.eq("strict") & contrasts.contrast.eq("hybrid_minus_real")].iloc[0]
    supported = strict_gain.delta_r2 > 0 and strict_gain.ci95_low > 0
    lines += ["", "## Leitura do resultado", "",
              f"O cenário corrigido Real+Sintético apresentou R² externo {strict_hybrid.r2:.6f} e "
              f"ΔR² contra Real de {strict_gain.delta_r2:+.6f}, com IC95% "
              f"[{strict_gain.ci95_low:+.6f}; {strict_gain.ci95_high:+.6f}]. "
              + ("Atende ao critério registrado de melhoria." if supported else
                 "Não atende ao critério registrado de melhoria. A correção do isolamento interno não garante melhora preditiva.")]
    strict_max = int(audit.loc[audit.arm.eq("strict"), "n_validation_plots_in_upstream_gan_training"].max())
    legacy_max = int(audit.loc[audit.arm.eq("legacy"), "n_validation_plots_in_upstream_gan_training"].max())
    lines += ["", "## Verificação do vazamento", "",
              f"A auditoria verificou {len(audit)} combinações de braço/cenário/fold/semente. "
              f"No método antigo, até {legacy_max} parcelas da validação interna participaram "
              f"dos treinos de GAN que influenciaram o treino do regressor. No corrigido: {strict_max}. "
              "O baseline somente real produziu predições idênticas nos dois braços a 2.000 épocas. "
              "O mecanismo de vazamento identificado foi removido neste experimento controlado.", "",
              "Os 42 checkpoints foram inspecionados em CPU: épocas, semente, canais e identidades "
              "de treino devem coincidir com o manifesto de cada conjunto de atributos. "
              "Os hashes dos pesos estão em checkpoint_audit.csv. Somente checkpoints completos "
              "entram nos resultados. Modelos GAN podem ser reaproveitados entre alvos agronômicos "
              "quando imagens e configuração são idênticas; os rótulos agronômicos não entram no treino da GAN.", "",
              "Os R² internos selecionados estão em internal_metrics.csv; são escores de seleção, "
              "não estimativas imparciais de generalização. A comparação final usa exclusivamente "
              "as predições dos blocos externos. O intervalo pareado usa 10.000 reamostragens de "
              "parcelas dentro de cada bloco, sem retreino; é condicional às predições e aos blocos "
              "observados. Não há correção por multiplicidade.", "",
              "A diferença entre o histórico de 200 épocas e os novos braços mistura efeitos do "
              "retreinamento e do número de épocas" + ("." if channel_match else
              ", além da configuração dos canais da GAN. Portanto, não isola o efeito das épocas ou da correção.") +
              " O contraste corrigido menos antigo, ambos com "
              "2.000 épocas, isola a correção da regressão. Não se pode generalizar a aprovação "
              "desta auditoria às outras pipelines ou a etapas não auditadas.", "",
              f"Resultados detalhados: `{out.resolve()}`."]
    if (destination / "DIAGNOSTICO.md").is_file():
        lines += ["", "Diagnóstico das predições extremas: [DIAGNOSTICO.md](DIAGNOSTICO.md)."]
    (destination / "RELATORIO.md").write_text("\n".join(lines) + "\n")
    return summary, contrasts, audit


def verify_completed_gans(out):
    import torch

    out = Path(out)
    rows = []
    for manifest in sorted((out / "features").glob("blocks*.json")):
        if manifest.name.endswith(".checkpoint.json"):
            continue
        metadata = json.loads(manifest.read_text())
        checkpoint = manifest.with_suffix(".pth")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for key in ("train_fids", "epochs", "seed", "aux_names"):
            if payload[key] != metadata[key]:
                raise AssertionError(f"Checkpoint e manifesto divergem: {checkpoint}, {key}")
        if payload["epochs"] != 2000:
            raise AssertionError(f"Checkpoint sem 2.000 épocas completas: {checkpoint}")
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        rows.append({"checkpoint": checkpoint.name, "epochs": payload["epochs"],
                     "seed": payload["seed"], "n_train_plots": len(payload["train_fids"]),
                     "train_fids": json.dumps(payload["train_fids"]), "sha256": digest.hexdigest()})
        del payload
    return pd.DataFrame(rows)


def run(args):
    import torch
    from milho_experiment.gan_variants import GanVariant
    torch.set_num_threads(4)
    if args.gan_variant and torch.cuda.is_available() and args.device != "cpu":
        # cuDNN 13 on this RTX 5090 caused native SIGSEGV during long GAN fits.
        # The existing GLCM GAN run completed with ATen CUDA kernels instead.
        torch.backends.cudnn.enabled = False
        print("cuDNN disabled for GAN variant training on this GPU", flush=True)
    if (not args.gan_variant and
            (args.gan_mode != "vanilla" or args.diffaugment or args.feature_matching or
             args.discriminator_scales != 1 or args.lambda_fm != 10.0)):
        raise ValueError("Use --gan-variant para ativar opções de GAN alternativas")
    gan_variant = (GanVariant(mode=args.gan_mode, diffaugment=args.diffaugment,
                              feature_matching=args.feature_matching,
                              discriminator_scales=args.discriminator_scales,
                              lambda_fm=args.lambda_fm)
                   if args.gan_variant else None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = build_season_records(args.stage4, args.table, 'R5', season=getattr(args, 'season', '2324'))
    if len(records) != 24 or pd.Series([r.block for r in records]).value_counts().to_dict() != {1: 6, 2: 6, 3: 6, 4: 6}:
        raise ValueError("Esperadas 24 parcelas em quatro blocos de seis.")
    if args.target == 'CHL_total':
        from dataclasses import replace
        records = [r for r in records if np.isfinite(r.target(args.target))]
        if getattr(args, 'season', '2324') == '2324':
            records = [replace(r, target_feature_policy='valid_real_r5_cire') for r in records]
        if len(records) != (23 if args.season == '2223' else 24):
            raise ValueError('Unexpected number of labelled chlorophyll units')
    file_hashes = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                   for record in crop_records(records) for path in (*record.history_paths, record.target_path)}
    identity = {"epochs": args.epochs, "seeds": args.seeds, "horizon": "R5", "target": args.target,
                "rs_mode": "rs_puro", "aux_names": [], "scenarios": list(SCENARIOS),
                "input_sha256": file_hashes, "table_sha256": hashlib.sha256(Path(args.table).read_bytes()).hexdigest(),
                "batch_size": 4, "protocol": "strict_downstream_v1"}
    if args.target == 'CHL_total':
        identity.update(labelled_fids=[r.fid for r in records],
                        labelled_blocks={str(r.fid): r.block for r in records},
                        target_feature_policy=records[0].target_feature_policy,
                        missing_labels='Excluded from both GAN and regression; no imputation')
    strict_only = getattr(args, 'strict_only', False)
    if strict_only:
        identity['strict_only'] = True
    if getattr(args, 'season', '2324') != '2324':
        identity.update(season=args.season, history_stages=list(records[0].history_stages),
                        target_feature_policy=records[0].target_feature_policy,
                        field_units={str(r.fid): [m.fid for m in crop_records([r])] for r in records},
                        feature_aggregation='mean of per-crop attributes before regression')
    if gan_variant is not None:
        identity["gan_variant"] = gan_variant.manifest()
    if args.reuse_gan_run:
        identity["reuse_gan_run"] = str(Path(args.reuse_gan_run).resolve())
    manifest = out / "experiment.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Diretório pertence a outro experimento.")
    write_json(manifest, identity)
    if args.reuse_gan_run:
        reuse_gan_features(args.reuse_gan_run, out, identity)
    predictions_path = out / "oof_predictions.csv"
    rows = pd.read_csv(predictions_path).to_dict("records") if predictions_path.is_file() else []
    for seed in args.seeds:
        features = FoldFeatures(records, out / "features", epochs=args.epochs, seed=seed,
                                device=original._device(args.device), gan_variant=gan_variant)
        for outer in range(1, 5):
            train = [r for r in records if r.block != outer]
            test = [r for r in records if r.block == outer]
            assert_disjoint(train, test)
            remaining = [s for s in SCENARIOS if not any(r["seed"] == seed and r["outer_block"] == outer
                                                       and r["scenario"] == s and r["arm"] == "strict" for r in rows)]
            if not remaining:
                continue
            train_bundle = features.crossfit(train)
            test_bundle = features.evaluation(train, test)
            for scenario in remaining:
                x_train, y_train, groups, x_test = original.scenario_matrices(
                    scenario, train, test, train_bundle, test_bundle, args.target, False)
                cv = GroupKFold(3)
                legacy = [(x_train[tr], y_train[tr], x_train[va], y_train[va])
                          for tr, va in cv.split(x_train, y_train, groups)]
                fold_audit = []
                strict = strict_folds(train, features, scenario, args.target, fold_audit)
                for arm, folds in ((("strict", strict),) if strict_only else (("legacy", legacy), ("strict", strict))):
                    estimator, details = select_regression(x_train, y_train, folds, seed=seed + outer, n_jobs=args.n_jobs)
                    values = np.asarray(estimator.predict(x_test)).ravel()
                    for record, value in zip(test, values):
                        rows.append({"arm": arm, "scenario": scenario, "seed": seed, "outer_block": outer,
                                     "fid": record.fid, "y": record.target(args.target), "prediction": float(value)})
                    write_json(out / f"selection_{arm}_{scenario}_o{outer}_s{seed}.json", details)
                    print(f"REGRESSION {arm} {scenario} outer={outer} seed={seed}: inner_r2={details['inner_r2']:.6f}, {details['model']}", flush=True)
                # Commit both arms together so interrupted work can be rerun safely.
                pd.DataFrame(rows).to_csv(predictions_path, index=False)
                write_json(out / f"split_audit_{scenario}_o{outer}_s{seed}.json", fold_audit)
                write_json(out / f"gan_audit_s{seed}.json", features.audit)
    frame = pd.DataFrame(rows)
    keys = ["arm", "scenario", "seed", "fid"]
    if frame.duplicated(keys).any() or len(frame) != (1 if strict_only else 2) * 3 * len(args.seeds) * len(records):
        raise AssertionError("OOF duplicado ou incompleto")
    baseline = frame.loc[frame.scenario.eq("augment_real")].pivot(index=["seed", "fid"], columns="arm", values="prediction")
    if not strict_only:
        np.testing.assert_allclose(baseline.legacy, baseline.strict, rtol=1e-10, atol=1e-10)
    summary, contrasts = report(out, Path(args.reference))
    write_json(out / "completion.json", {"completed_utc": datetime.now(timezone.utc).isoformat(),
                                        "target": args.target,
                                        "epochs": args.epochs, "seeds": args.seeds,
                                        "paired_baseline_identical": not strict_only, "n_oof_rows": len(frame)})
    print(summary.to_string(index=False), flush=True)
    print(contrasts.to_string(index=False), flush=True)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--season', choices=['2324', '2223'], default='2324')
    ap.add_argument('--strict-only', action='store_true')
    ap.add_argument("--stage4", default="artifacts/archive/legacy/pipeline/stage4_2324")
    ap.add_argument("--table", default="data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx")
    ap.add_argument("--reference", default="artifacts/runs/2324_temporal_gan_value/results")
    ap.add_argument("--out", default="artifacts/runs/2324_strict_gan_regression_e2000/results")
    ap.add_argument("--target", choices=["Biomassa", "Produtividade", "CHL_total"], default="Biomassa")
    ap.add_argument("--reuse-gan-run", type=Path, default=None,
                    help="reutiliza modelos e atributos de imagens de uma execução compatível já concluída")
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 11, 23])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--gan-variant", action="store_true",
                    help="ativa o treino das variantes; comportamento padrão preserva a Pix2Pix histórica")
    ap.add_argument("--gan-mode", choices=["vanilla", "hinge", "lsgan"], default="vanilla")
    ap.add_argument("--diffaugment", action="store_true")
    ap.add_argument("--feature-matching", action="store_true")
    ap.add_argument("--discriminator-scales", type=int, choices=[1, 2], default=1)
    ap.add_argument("--lambda-fm", type=float, default=10.0)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
