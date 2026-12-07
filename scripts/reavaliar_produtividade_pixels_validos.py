"""Reavaliação controlada: GANs fixas, CIrededge com denominador válido.

Não altera imagens, checkpoints, atributos ou predições do experimento original.
As arquiteturas por bloco permanecem as previamente selecionadas; a seleção dos
regressores é refeita integralmente dentro dos folds com os atributos corrigidos.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from milho_experiment.indices import rrenir_indices
from milho_experiment.temporal import build_records, load_record, paired_stratified_bootstrap_delta
from milho_experiment.pipeline.stage_06_datasets.stage6_features_ortho import parcel_features
from milho_experiment.pipeline.stage_08_scenarios import strict_gan_regression as strict

OUT = ROOT / 'artifacts/runs/2324_productivity_valid_cire'


def valid_cire(image):
    """Mesma máscara original; exclui apenas denominador <=0 ou não finito."""
    idx = rrenir_indices(image)
    mask = idx['NDVI'] > .3
    if mask.sum() < 200:
        mask = np.ones(image.shape[:2], bool)
    valid = mask & np.isfinite(image[..., 1]) & (image[..., 1] > 0)
    valid &= np.isfinite(image[..., 2]) & np.isfinite(idx['CIrededge'])
    return (float(np.mean(idx['CIrededge'][valid])) if valid.any() else np.nan,
            int((mask & ~valid).sum()))


class CorrectedFeatures(strict.FoldFeatures):
    def __init__(self, records, source, destination, seed, device):
        metadata = json.loads((source / 'experiment.json').read_text())
        variant = None
        if 'gan_variant' in metadata:
            from milho_experiment.gan_variants import GanVariant
            variant = GanVariant(**metadata['gan_variant'])
        super().__init__(records, destination / 'features', epochs=2000, seed=seed,
                         device=device, gan_variant=variant)
        self.source = source
        self.destination = destination
        self.names = sorted(parcel_features(np.ones((16, 16, 3), dtype=np.float32)))
        self.ci = self.names.index('CIrededge')

    def _evaluation_unlocked(self, train, validation):
        key = 'blocks' + '-'.join(map(str, sorted({r.block for r in train}))) + f'_s{self.seed}_e2000'
        source_prefix = self.source / 'features' / key
        prefix = self.out / key
        if not prefix.with_suffix('.npz').is_file():
            identity = json.loads(source_prefix.with_suffix('.json').read_text())
            assert identity['train_fids'] == sorted(r.fid for r in train)
            assert identity['aux_names'] == []
            excluded = [r for r in self.records if r.fid not in identity['train_fids']]
            checkpoint = source_prefix.with_suffix('.pth')
            assert checkpoint.is_file(), checkpoint
            # Match original inference kernels: historical Pix2Pix used cuDNN;
            # the adversarial variants explicitly disabled it on this GPU.
            torch.backends.cudnn.enabled = self.gan_variant is None
            # Restore only; the existence assertion above prevents new GAN training.
            generator = strict.original.train_gan(
                train, (), epochs=2000, seed=self.seed, batch_size=4, device=self.device,
                checkpoint=checkpoint, gan_variant=self.gan_variant)
            fake = strict.original.generate(generator, excluded, (), self.device)
            del generator
            with np.load(source_prefix.with_suffix('.npz')) as z:
                arrays = {k: z[k].copy() for k in z.files}
            audit = []
            for r in excluded:
                history, target = load_record(r)
                for kind, images in [('H', history), ('T', [target]), ('S', [fake[r.fid]])]:
                    for i, image in enumerate(images):
                        value, invalid = valid_cire(image)
                        offset = i * len(self.names) + self.ci
                        old = float(arrays[f'{r.fid}_{kind}'][offset])
                        # Synthetic inference is checked against the persisted features.
                        # Unchanged synthetic features retain their original bits.
                        reconstructed_original = old
                        if kind == 'S':
                            original = parcel_features(image)['CIrededge']
                            np.testing.assert_allclose(original, old, rtol=2e-4, atol=2e-5)
                            reconstructed_original = original
                        if invalid:
                            arrays[f'{r.fid}_{kind}'][offset] = value
                        audit.append(dict(fid=r.fid, kind=kind, stage_index=i,
                                          invalid_pixels=invalid, old_cire=old,
                                          reconstructed_original_cire=reconstructed_original,
                                          new_cire=float(arrays[f'{r.fid}_{kind}'][offset])))
            np.savez_compressed(prefix.with_suffix('.npz'), **arrays)
            strict.write_json(prefix.with_suffix('.json'), identity)
            pd.DataFrame(audit).to_csv(prefix.with_suffix('.validity.csv'), index=False)
            strict.write_json(prefix.with_suffix('.provenance.json'), {
                'source_cache': str(source_prefix.with_suffix('.npz')),
                'source_sha256': hashlib.sha256(source_prefix.with_suffix('.npz').read_bytes()).hexdigest(),
                'checkpoint': str(checkpoint), 'rule': 'CIrededge: finite NIR, finite RedEdge > 0; same NDVI mask',
                'cudnn_enabled': self.gan_variant is None,
                'gan_retrained': False})
            print('FEATURES', self.source.parent.name, key, flush=True)
        return super()._evaluation_unlocked(train, validation)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    records = build_records(ROOT / 'artifacts/archive/legacy/pipeline/stage4_2324',
                            ROOT / 'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx', 'R5')
    assert len(records) == 24
    choices = pd.read_csv(ROOT / 'artifacts/runs/2324_pix2pix_ablation/choices_multiscale.csv')
    choices = choices[choices.target == 'Produtividade']
    choices.to_csv(OUT / 'fixed_gan_choices.csv', index=False)
    strict.write_json(OUT / 'protocol.json', {
        'target': 'Produtividade', 'n': 24, 'seeds': [7, 11, 23],
        'rule': 'Exclude CIrededge pixels with nonfinite NIR or nonfinite/nonpositive RedEdge; preserve original NDVI mask',
        'scope': 'Downstream CIrededge aggregation only; images and GAN weights unchanged',
        'architecture_selection': 'Fixed to original choices_multiscale; not repeated',
        'regression_selection': 'Repeated strict nested CV, original full grid',
        'interpretation': 'Exploratory reanalysis after inspecting external errors'})
    prediction_path = OUT / 'oof_predictions.csv'
    rows = pd.read_csv(prediction_path).to_dict('records') if prediction_path.exists() else []
    for seed in (7, 11, 23):
        providers = {}
        for choice in choices.itertuples():
            outer = choice.outer_block
            source = ROOT / choice.source
            if str(source) not in providers:
                dest = OUT / choice.chosen_variant
                providers[str(source)] = CorrectedFeatures(records, source, dest, seed, device)
            features = providers[str(source)]
            train = [r for r in records if r.block != outer]
            test = [r for r in records if r.block == outer]
            for scenario in strict.SCENARIOS:
                if any(r['seed'] == seed and r['outer_block'] == outer and r['scenario'] == scenario for r in rows):
                    continue
                train_bundle = features.crossfit(train)
                test_bundle = features.evaluation(train, test)
                x, y, _, xt = strict.original.scenario_matrices(
                    scenario, train, test, train_bundle, test_bundle, 'Produtividade', False)
                audit = []
                folds = strict.strict_folds(train, features, scenario, 'Produtividade', audit)
                estimator, details = strict.select_regression(x, y, folds, seed=seed + outer, n_jobs=4)
                strict.write_json(OUT / f'selection_{scenario}_o{outer}_s{seed}.json', details)
                strict.write_json(OUT / f'isolation_{scenario}_o{outer}_s{seed}.json', audit)
                for r, pred in zip(test, np.asarray(estimator.predict(xt)).ravel()):
                    rows.append(dict(seed=seed, outer_block=outer, scenario=scenario,
                                     fid=r.fid, y=r.productivity, prediction=float(pred),
                                     chosen_variant=choice.chosen_variant))
                pd.DataFrame(rows).to_csv(prediction_path, index=False)
                print('REGRESSION', seed, outer, scenario, details['model'], details['inner_r2'], flush=True)
    p = pd.DataFrame(rows)
    assert len(p) == 216 and not p.duplicated(['seed', 'fid', 'scenario']).any()
    ensemble = p.groupby(['fid', 'outer_block', 'y', 'scenario'], as_index=False).prediction.mean()
    ensemble.to_csv(OUT / 'oof_ensemble.csv', index=False)
    summary = []
    for scenario, d in ensemble.groupby('scenario'):
        summary.append(dict(scenario=scenario, n=len(d), r2=r2_score(d.y, d.prediction),
                            rmse=np.sqrt(mean_squared_error(d.y, d.prediction)),
                            mae=mean_absolute_error(d.y, d.prediction)))
    wide = ensemble.pivot(index=['fid', 'outer_block', 'y'], columns='scenario', values='prediction').reset_index()
    lo, hi = paired_stratified_bootstrap_delta(wide.y, wide.augment_real, wide.augment_hybrid, wide.outer_block)
    summary.append(dict(scenario='hybrid_minus_real', n=len(wide),
                        r2=r2_score(wide.y, wide.augment_hybrid)-r2_score(wide.y, wide.augment_real),
                        ci95_low=lo, ci95_high=hi))
    pd.DataFrame(summary).to_csv(OUT / 'summary.csv', index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    strict.write_json(OUT / 'completion.json', {'n_predictions': len(p), 'all_24_parcels_retained': True})


if __name__ == '__main__':
    main()
