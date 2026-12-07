"""Consolida a reanálise R5 com máscara exclusiva do CIrededge real de fid=131.

Reutiliza pesos imutáveis, refaz regressões aninhadas e seleção por etapas,
reavalia a ablação de auxiliares e gera o pacote de figuras independente.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from milho_experiment.parcel131_correction import POLICY, corrected_cire
from milho_experiment.temporal import build_records, load_record
from milho_experiment.pipeline.stage_06_datasets.stage6_features_ortho import parcel_features
from milho_experiment.pipeline.stage_08_scenarios import strict_gan_regression as strict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/runs/2324_parcel131_only'
FIGURES = ROOT / 'artifacts/analysis/temporal_visual_comparison/parcela131_corrigida'
TARGETS = ('Biomassa', 'Produtividade')
VARIANTS = ('baseline', 'robust', 'hinge', 'lsgan', 'multiscale_vanilla', 'multiscale_lsgan')


def read_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records():
    return build_records(ROOT / 'artifacts/archive/legacy/pipeline/stage4_2324',
                         ROOT / 'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx', 'R5')


def source_run(variant, target):
    if variant == 'baseline':
        suffix = 'e2000' if target == 'Biomassa' else 'productivity_e2000'
        return ROOT / f'artifacts/runs/2324_strict_gan_regression_{suffix}/results'
    return ROOT / 'artifacts/runs/2324_pix2pix_ablation' / variant / target.lower()


def destination(variant, target):
    return OUT / 'variants' / variant / target.lower()


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {'policy': POLICY, 'targets': TARGETS, 'seeds': [7, 11, 23],
                'variants': VARIANTS, 'selection': 'original staged strict inner-CV selection',
                'status': 'exploratory after external-error inspection',
                'retrain_gan': False, 'all_24_parcels_retained': True}
    path = OUT / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(protocol)):
        raise ValueError('Protocolo incompatível com a execução existente')
    strict.write_json(path, protocol)
    recs = records()
    r = next(r for r in recs if r.fid == 131)
    _, image = load_record(r)
    names = sorted(parcel_features(image))
    ci = names.index('CIrededge')
    old_value = parcel_features(image)['CIrededge']
    value, mask = corrected_cire(image, fid=131, stage='R5', kind='T', original=old_value)
    assert mask.sum() == 5
    np.save(OUT / 'excluded_pixels_R5_real_fid131.npy', mask)
    strict.write_json(OUT / 'mask.json', {'fid': 131, 'stage': 'R5', 'kind': 'T',
                      'excluded_pixels': int(mask.sum()), 'old_cire': old_value, 'new_cire': value,
                      'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(), 'policy': POLICY})
    checked_inputs = {}
    changes = []
    for variant in VARIANTS:
        for target in TARGETS:
            source = source_run(variant, target)
            assert (source / 'completion.json').exists(), source
            identity = json.loads((source / 'experiment.json').read_text())
            for filename, expected in identity['input_sha256'].items():
                if filename not in checked_inputs:
                    checked_inputs[filename] = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
                assert checked_inputs[filename] == expected, filename
            table = ROOT / 'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx'
            assert hashlib.sha256(table.read_bytes()).hexdigest() == identity['table_sha256']
            dest = destination(variant, target)
            cache_dir = dest / 'features'
            cache_dir.mkdir(parents=True, exist_ok=True)
            strict.write_json(dest / 'experiment.json', {**identity, 'correction': POLICY,
                              'source_run': str(source)})
            paths = sorted((source / 'features').glob('blocks*_s*_e2000.npz'))
            assert len(paths) == 42, (source, len(paths))
            for path in paths:
                meta = json.loads(path.with_suffix('.json').read_text())
                with np.load(path) as original:
                    arrays = {k: original[k].copy() for k in original.files}
                changed = '131_T' in arrays
                if changed:
                    np.testing.assert_allclose(arrays['131_T'][ci], old_value, rtol=1e-7)
                    arrays['131_T'][ci] = value
                output = cache_dir / path.name
                if output.exists():
                    with np.load(output) as existing:
                        for key, array in arrays.items():
                            np.testing.assert_array_equal(existing[key], array)
                else:
                    np.savez_compressed(output, **arrays)
                strict.write_json(output.with_suffix('.json'), meta)
                checkpoint = path.with_suffix('.pth')
                assert checkpoint.exists()
                link = output.with_suffix('.pth')
                if not link.exists():
                    link.symlink_to(checkpoint.resolve())
                provenance = {'source': str(path),
                              'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                              'changed_keys': ['131_T.CIrededge'] if changed else [], 'policy': POLICY}
                strict.write_json(output.with_suffix('.provenance.json'), provenance)
                changes.append(dict(variant=variant, target=target, cache=path.name,
                                    changed=int(changed), source_sha256=provenance['source_sha256']))
    pd.DataFrame(changes).to_csv(OUT / 'cache_inventory.csv', index=False)
    strict.write_json(OUT / 'input_verification.json', {'n_images': len(checked_inputs),
                      'original_input_hashes_match': True, 'table_hashes_match': True})
    print('PREPARED: 504 caches; only real fid131 CIrededge changed', flush=True)


def regression_job(job):
    variant, target = job
    torch.set_num_threads(1)
    recs = records()
    out = destination(variant, target)
    meta = json.loads((out / 'experiment.json').read_text())
    gan_variant = None
    if 'gan_variant' in meta:
        from milho_experiment.gan_variants import GanVariant
        gan_variant = GanVariant(**meta['gan_variant'])
    path = out / 'oof_predictions.csv'
    rows = pd.read_csv(path).to_dict('records') if path.exists() else []
    for seed in (7, 11, 23):
        features = strict.FoldFeatures(recs, out / 'features', epochs=2000,
                                       seed=seed, device=torch.device('cpu'), gan_variant=gan_variant)
        for outer in range(1, 5):
            train = [r for r in recs if r.block != outer]
            test = [r for r in recs if r.block == outer]
            for scenario in strict.SCENARIOS:
                if any(r['seed'] == seed and r['outer_block'] == outer and r['scenario'] == scenario for r in rows):
                    continue
                train_bundle = features.crossfit(train)
                test_bundle = features.evaluation(train, test)
                x, y, _, xt = strict.original.scenario_matrices(
                    scenario, train, test, train_bundle, test_bundle, target, False)
                audit = []
                folds = strict.strict_folds(train, features, scenario, target, audit)
                model, details = strict.select_regression(x, y, folds, seed=seed+outer, n_jobs=2)
                strict.write_json(out / f'selection_strict_{scenario}_o{outer}_s{seed}.json', details)
                strict.write_json(out / f'isolation_{scenario}_o{outer}_s{seed}.json', audit)
                for record, pred in zip(test, np.asarray(model.predict(xt)).ravel()):
                    rows.append(dict(arm='strict', scenario=scenario, seed=seed, outer_block=outer,
                                     fid=record.fid, y=record.target(target), prediction=float(pred)))
                pd.DataFrame(rows).to_csv(path, index=False)
                print('FIT', variant, target, seed, outer, scenario, flush=True)
    frame = pd.DataFrame(rows)
    assert len(frame) == 216 and not frame.duplicated(['seed', 'fid', 'scenario']).any()
    ensemble = frame.groupby(['arm', 'scenario', 'fid', 'outer_block', 'y'], as_index=False).prediction.mean()
    ensemble.to_csv(out / 'oof_predictions_ensemble.csv', index=False)
    summary = [dict(scenario=scenario, n=len(part), **strict.metrics(part))
               for scenario, part in ensemble.groupby('scenario')]
    pd.DataFrame(summary).to_csv(out / 'summary.csv', index=False)
    strict.write_json(out / 'completion.json', {'n_predictions': len(frame), 'policy': POLICY,
                      'source_gan_weights_reused': True, 'selection_repeated': True})
    return variant, target


def regress(workers):
    jobs = [(v, t) for v in VARIANTS for t in TARGETS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(regression_job, jobs):
            print('COMPLETE', *result, flush=True)


def assemble():
    ablation = read_module('ablation_p131', 'run_pix2pix_ablation.py')
    args = SimpleNamespace(out=OUT / 'variants',
                           baseline_biomass=destination('baseline', 'Biomassa'),
                           baseline_productivity=destination('baseline', 'Produtividade'))
    for stage in ('robust', 'loss', 'multiscale'):
        ablation.assemble(args, stage)
        for name in ('choices', 'oof_selected', 'summary'):
            shutil.copy2(args.out / f'{name}_{stage}.csv', OUT / f'{name}_{stage}.csv')
    # Record exactly which trained multiscale candidates were available.
    choices = pd.read_csv(OUT / 'choices_loss.csv')
    choices['multiscale_candidate_available'] = choices.chosen_variant.map(
        lambda x: x != 'hinge')
    choices.to_csv(OUT / 'selection_availability.csv', index=False)


def glcm():
    module = read_module('glcm_p131', 'run_glcm_band_gan.py')
    original_out = module.OUT
    out = OUT / 'glcm_band_gan'
    restore_fn = module.fit_or_load
    real_vectors = {}
    def corrected_bundle(recs, fakes):
        # This experiment uses only T/S. History descriptors are not predictors
        # here; avoid extracting them four extra times per image and unit.
        bundle = {}
        for r in recs:
            if r.fid not in real_vectors:
                _, image = load_record(r)
                features = parcel_features(image)
                value, _ = corrected_cire(image, fid=r.fid, stage='R5', kind='T',
                                           original=features['CIrededge'])
                features['CIrededge'] = value
                real_vectors[r.fid] = np.array([features[k] for k in sorted(features)], dtype=float)
            fake_features = parcel_features(fakes[r.fid])
            bundle[r.fid] = {'T': real_vectors[r.fid].copy(),
                            'S': np.array([fake_features[k] for k in sorted(fake_features)], dtype=float)}
        return bundle
    def restore(recs, attrs, seed, checkpoint, device):
        source = original_out / checkpoint.relative_to(out)
        assert source.is_file(), source
        return restore_fn(recs, attrs, seed, source, device)
    module.feature_bundle = corrected_bundle
    module.fit_or_load = restore
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    module.run(out, torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    frame = pd.read_csv(out / 'figure6_data.csv')
    frame['protocol_id'] = 'glcm_band_nested_r5_e2000_p131_only_v1'
    frame.to_csv(out / 'figure6_data.csv', index=False)
    old = pd.read_csv(original_out / 'oof_predictions.csv').sort_values(['target','outer_block','arm','seed','fid'])
    new = pd.read_csv(out / 'oof_predictions.csv').sort_values(['target','outer_block','arm','seed','fid'])
    np.testing.assert_allclose(old.ssim, new.ssim, rtol=1e-5, atol=1e-6)
    strict.write_json(out / 'correction_provenance.json', {'policy': POLICY,
                      'source': str(original_out), 'gan_retrained': False,
                      'auxiliary_selection_unchanged': 'Uses only V6/V8/V13/R2; correction is R5 only',
                      'ssim_matches_original': True})


def figures():
    env = {**os.environ, 'ABC_FIGURES_RUN': str(OUT), 'FIGURES_OUT': str(FIGURES),
           'ABC_FIGURE6_INPUT': str(OUT / 'glcm_band_gan/figure6_data.csv'),
           'ABC_FIGURES_DEVICE': 'cuda' if torch.cuda.is_available() else 'cpu'}
    subprocess.run([sys.executable, str(ROOT / 'scripts/gerar_figuras_completas_20261113.py')],
                   env=env, cwd=ROOT, check=True)


def finalize():
    """Verifica escopo, isolamento e dependências antes de marcar conclusão."""
    names = sorted(parcel_features(np.ones((16, 16, 3), np.float32)))
    ci = names.index('CIrededge')
    caches = 0
    changed = 0
    for path in OUT.glob('variants/*/*/features/*.provenance.json'):
        provenance = json.loads(path.read_text())
        source = Path(provenance['source'])
        assert hashlib.sha256(source.read_bytes()).hexdigest() == provenance['source_sha256']
        corrected = path.with_name(path.name.replace('.provenance.json', '.npz'))
        with np.load(source) as old, np.load(corrected) as new:
            assert set(old.files) == set(new.files)
            for key in old.files:
                a, b = old[key], new[key]
                if key == '131_T':
                    keep = np.arange(len(a)) != ci
                    np.testing.assert_array_equal(a[keep], b[keep])
                    assert b[ci] < 1 and a[ci] > 70
                    changed += 1
                else:
                    np.testing.assert_array_equal(a, b)
        caches += 1
    assert caches == 504 and changed == 252, (caches, changed)
    masks = list(OUT.rglob('*.npy'))
    assert masks == [OUT / 'excluded_pixels_R5_real_fid131.npy']
    assert np.load(masks[0]).sum() == 5
    audits = 0
    for path in OUT.glob('variants/*/*/isolation_*.json'):
        for fold in json.loads(path.read_text()):
            train = set(fold['regression_train_fids'])
            validation = set(fold['validation_fids'])
            assert not train & validation
            for source in fold['gan_sources']:
                assert set(source['train_fids']) <= train
                assert not set(source['train_fids']) & set(source['evaluation_fids'])
        audits += 1
    assert audits == 432, audits
    unchanged = 0
    for path in OUT.glob('variants/*/*/experiment.json'):
        source = Path(json.loads(path.read_text())['source_run'])
        for selection in path.parent.glob('selection_strict_*_o4_s*.json'):
            a = json.loads(selection.read_text())['inner_r2']
            b = json.loads((source / selection.name).read_text())['inner_r2']
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
            unchanged += 1
    assert unchanged == 108
    data = pd.read_csv(OUT / 'oof_selected_multiscale.csv')
    assert len(data) == 432 and not data.duplicated(['target','seed','fid','scenario']).any()
    assert data.groupby(['target','scenario','seed']).fid.nunique().eq(24).all()
    summary = pd.read_csv(OUT / 'summary_multiscale.csv')
    original = pd.read_csv(ROOT / 'artifacts/runs/2324_pix2pix_ablation/summary_multiscale.csv')
    comparison = original.merge(summary, on=['target','scenario','n'], suffixes=('_original','_p131'))
    comparison.to_csv(OUT / 'comparison.csv', index=False)
    ensemble = data.groupby(['target','fid','outer_block','y','scenario'], as_index=False).prediction.mean()
    ensemble.to_csv(OUT / 'oof_ensemble.csv', index=False)
    ensemble[ensemble.fid == 131].to_csv(OUT / 'parcel131.csv', index=False)
    glcm_root = OUT / 'glcm_band_gan'
    assert json.loads((glcm_root / 'correction_provenance.json').read_text())['ssim_matches_original']
    glcm_predictions = pd.read_csv(glcm_root / 'oof_predictions.csv')
    assert len(glcm_predictions) == 288
    assert not glcm_predictions.duplicated(['target','arm','seed','fid']).any()
    glcm_source = ROOT / 'artifacts/runs/2324_glcm_band_gan/results'
    for path in glcm_root.glob('*/block*/*/seed*/identity.json'):
        assert json.loads(path.read_text()) == json.loads((glcm_source / path.relative_to(glcm_root)).read_text())
    expected_figures = ('figura1_temporal', 'figura2_reconstrucao', 'figura3_atributos',
                        'figura4_cenarios', 'figura5_ganho', 'figura6_mapas_auxiliares',
                        'figura7_importancia_atributos')
    for name in expected_figures:
        for ext in ('png','pdf','svg'):
            assert (FIGURES / f'{name}.{ext}').stat().st_size > 1000
    pd.testing.assert_frame_equal(pd.read_csv(FIGURES / 'figura4_dados.csv'), summary)
    checks = pd.read_csv(FIGURES / 'figura7_reconstrucao_modelos.csv')
    assert len(checks) == 24 and checks.max_prediction_difference.max() < .001
    strict.write_json(OUT / 'verification.json', {
        'cache_files_verified': caches, 'changed_vectors': changed,
        'only_changed_coordinate': '131_T.CIrededge', 'other_parcels_bit_identical': True,
        'all_synthetic_vectors_bit_identical': True, 'all_image_arrays_unchanged': True,
        'mask_files': [str(p.relative_to(OUT)) for p in masks], 'excluded_pixels': 5,
        'isolation_files_verified': audits, 'unchanged_inner_scores_outer4': unchanged,
        'n_selected_predictions': len(data), 'n_glcm_predictions': len(glcm_predictions),
        'model_reconstruction_checks': len(checks), 'figure_files_verified': 21})
    text = '# Reanálise R5 — máscara exclusiva da parcela 131\n\n'
    text += ('Este é o pacote consolidado da correção solicitada. Mantém as 24 parcelas e exclui '
             'cinco pixels somente da média de CIrededge real da parcela 131, em R5. '
             'A parcela 130, todas as imagens sintéticas, os demais atributos e as imagens '
             'de entrada permanecem intactos.\n\n')
    text += '| Alvo | Cenário | R² | RMSE | MAE |\n|---|---|---:|---:|---:|\n'
    labels = {'augment_real':'Real', 'augment_synthetic':'Sintético', 'augment_hybrid':'Real + sintético'}
    for r in summary[summary.scenario.isin(labels)].itertuples():
        text += f'| {r.target} | {labels[r.scenario]} | {r.r2:.6f} | {r.rmse:.2f} | {r.mae:.2f} |\n'
    text += '\nGanho pareado de Real + Sintético versus Real:\n\n'
    for r in summary[summary.scenario == 'hybrid_minus_real'].itertuples():
        text += f'- {r.target}: ΔR² = {r.r2:+.6f}; IC95% [{r.ci95_low:+.6f}; {r.ci95_high:+.6f}].\n'
    text += '''
O intervalo de produtividade inclui zero: não demonstra ganho conclusivo neste protocolo. Os intervalos usam 10.000 reamostragens pareadas dentro de bloco, sem retreinamento. A reanálise é exploratória porque a correção foi definida após examinar erros externos. Não equivale a uma previsão operacional sem adquirir R5: o teste dos regressores usa R5 real em todos os cenários.

## O que foi refeito

- 504 caches de atributos verificados; 252 contêm a coordenada real de fid=131 corrigida. Cada valor fora dessa coordenada coincide exatamente com a origem.
- 432 seleções de regressor (duas tarefas, seis variantes, três cenários, quatro blocos e três sementes), com a grade original e isolamento estrito dos folds internos.
- Seleção de variantes por etapas usando apenas escores internos médios das três sementes. Os 24 testes externos de cada alvo entram somente após a escolha.
- Ablação sem/com mapas auxiliares: 48 unidades, 288 predições, mesmo ExtraTrees fixo e mesmos checkpoints/seleções de mapas. SSIM confere com a origem; os mapas dependem somente de V6/V8/V13/R2, que não mudaram.
- Sete figuras com PNG, PDF vetorial e SVG, dados de suporte e importância por permutação recalculada. As 24 reconstruções dos regressores da figura 7 coincidem com as novas predições.

Na figura 3, CIrededge conserva valores extremos de imagens sintéticas, sem removê-los ou corrigi-los fora do escopo autorizado. Os eixos symlog permitem visualizar todos os pontos; correlação e MAE continuam calculados na escala original. A máscara exclusiva da parcela 131 não resolve esses outros extremos.

## Limite da busca de variantes

O conjunto treinado reutilizado é baseline, robust, hinge, LSGAN, multiscale_vanilla e multiscale_lsgan. Não foi treinada uma nova arquitetura nesta consolidação. O executor original admite a ausência de uma variante multiescala, mantendo a vencedora de escala única nesse caso. Após a correção, biomassa/bloco 1 escolhe hinge; não há checkpoint multiscale_hinge para comparar. Isso está registrado em `selection_availability.csv`. Os resultados de seleção valem para as variantes disponíveis; não constituem uma busca exaustiva de arquiteturas.

## Dependências e versões

Os pesos GAN foram reutilizados: nem entradas RRENIR, nem alvos de imagem, nem canais auxiliares mudaram. As únicas máscaras novas estão no arquivo `excluded_pixels_R5_real_fid131.npy`. Não se reutilizou o resultado anterior de correção geral (R² de produtividade híbrida 0,582): aquele protocolo também corrigia outras parcelas e sintéticos.

Esta pasta e `artifacts/analysis/temporal_visual_comparison/parcela131_corrigida/` são as fontes desta reanálise. Experimentos anteriores, relatórios antigos, o notebook original e os PDFs fornecidos permanecem históricos e não foram sobrescritos. Os resultados pooled, outras safras, buscas temporais antigas e manuscritos recebidos não devem ser apresentados como recalculados por esta execução. A nova política é explícita no módulo `parcel131_correction.py`; o extrator padrão de outros experimentos permanece preservado.

## Reprodução

Na raiz do repositório: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/consolidar_correcao_parcela131.py all`.

As etapas prepare/regress/assemble/glcm/figures/finalize também podem ser executadas separadamente. O notebook `Notebook_Correcao_Parcela131.ipynb` abre as tabelas e as sete figuras deste pacote. `verification.json`, `cache_inventory.csv`, `input_verification.json`, `mask.json` e `artifact_manifest.csv` documentam o escopo e a proveniência.
'''
    (OUT / 'RELATORIO.md').write_text(text)
    FIGURES.mkdir(parents=True, exist_ok=True)
    (FIGURES / 'LEIA_ME.md').write_text(text)
    # Separate notebook preserves the user's edited original and historical outputs.
    cells = [dict(cell_type='markdown', metadata={}, id='protocol',
                  source=['# Correção exclusiva da parcela 131\n\n',
                          'Pacote R5 de biomassa/produtividade. Cinco pixels excluídos apenas do CIrededge real de fid=131.\n',
                          'Resultados exploratórios; o IC95% de produtividade inclui zero.\n'])]
    code = "from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\nRUN = Path('artifacts/runs/2324_parcel131_only')\nFIGURES = Path('artifacts/analysis/temporal_visual_comparison/parcela131_corrigida')\ndisplay(pd.read_csv(RUN / 'summary_multiscale.csv'))\ndisplay(pd.read_csv(RUN / 'choices_multiscale.csv'))\ndisplay(Markdown((RUN / 'RELATORIO.md').read_text()))\n"
    cells.append(dict(cell_type='code', metadata={}, id='results', source=code.splitlines(True),
                      execution_count=None, outputs=[]))
    for i, name in enumerate(expected_figures, 1):
        code = f"display(Image(filename=str(FIGURES / '{name}.png')))\n"
        cells.append(dict(cell_type='markdown', metadata={}, id=f'title-{i}', source=[f'## Figura {i}\n']))
        cells.append(dict(cell_type='code', metadata={}, id=f'figure-{i}', source=[code], execution_count=None, outputs=[]))
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name':'Python 3', 'language':'python', 'name':'python3'},
                 'language_info': {'name':'python','version':'3.12'}}, 'nbformat':4, 'nbformat_minor':5}
    (ROOT / 'Notebook_Correcao_Parcela131.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False)+'\n')
    inventory = []
    for base in (OUT, FIGURES):
        for path in sorted(base.rglob('*')):
            if path.is_file() and not path.is_symlink() and path.name not in ('artifact_manifest.csv', 'completion.json'):
                inventory.append(dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    pd.DataFrame(inventory).to_csv(OUT / 'artifact_manifest.csv', index=False)
    strict.write_json(OUT / 'completion.json', {'completed': True, 'policy': POLICY,
                      'scope': 'R5 current six-trained-variant ablation and auxiliary-map ablation',
                      'report': str(OUT / 'RELATORIO.md'), 'figures': str(FIGURES)})
    print(summary.to_string(index=False), flush=True)
    print('VERIFIED AND COMPLETE', OUT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'regress', 'assemble', 'glcm', 'figures', 'finalize', 'all'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    for stage in ('prepare', 'regress', 'assemble', 'glcm', 'figures', 'finalize'):
        if args.stage in (stage, 'all'):
            regress(args.workers) if stage == 'regress' else globals()[stage]()


if __name__ == '__main__':
    main()
