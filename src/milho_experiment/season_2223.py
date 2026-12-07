"""Independent replication of the 23/24 R5 package on 22/23 field units."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np
import pandas as pd
import torch

from .temporal import build_season_records, crop_records, load_record
from .season_cire import POLICY_2223, corrected_cire_2223
from .pipeline.stage_08_scenarios import strict_gan_regression as strict

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'artifacts/runs/2223_r5_replication'
STAGE4 = ROOT / 'artifacts/runs/2223_stage4_phenology/results'
STAGE5 = ROOT / 'artifacts/archive/legacy/pipeline/band5_2223'
TABLE = ROOT / 'data/raw/safra_2022_2023/field/parametros_2223_normalizado.xlsx'
SEEDS = (7, 11, 23)
TARGETS = ('Biomassa', 'Produtividade')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp(out, phase, **values):
    strict.write_json(out / 'status.json', {'phase': phase,
        'updated_utc': datetime.now(timezone.utc).isoformat(), **values})
    print(json.dumps({'phase': phase, **values}, ensure_ascii=False), flush=True)


def records():
    return build_season_records(STAGE4, TABLE, season='2223')


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    recs = records()
    crops = crop_records(recs)
    paths = {p for r in crops for p in (*r.history_paths, r.target_path)}
    audits=[]
    for r in crops:
        if r.fid in POLICY_2223['crop_fids']:
            _,target=load_record(r)
            original=strict.original.parcel_features(target)['CIrededge']
            value,mask=corrected_cire_2223(target,fid=r.fid,original=original)
            if mask.sum()!=POLICY_2223['excluded_pixel_counts'][str(r.fid)]:
                raise ValueError(f'Audited invalid-pixel count changed for {r.fid}')
            np.save(out/f'excluded_cire_R5_crop{r.fid}.npy',mask)
            audits.append(dict(crop_fid=r.fid,invalid_pixels=int(mask.sum()),raw_cire=original,valid_cire=value))
    pd.DataFrame(audits).to_csv(out/'cire_correction_audit.csv',index=False)
    band_manifest = pd.read_csv(STAGE5 / 'manifest.csv')
    indexed_bands = band_manifest.set_index(['fid','stage'])
    alignment_errors = []
    for crop in crops:
        target=np.load(crop.target_path)
        if target.shape!=(256,256,3) or not np.isfinite(target).all():
            raise ValueError(f'Invalid R5 target: crop {crop.fid}')
        for stage,path in zip(crop.history_stages,crop.history_paths):
            row=indexed_bands.loc[(crop.fid,stage)]
            cube=np.load(STAGE5/'npy5'/f'{row.tag}.npy')
            refl=np.load(path)
            if refl.shape!=(256,256,3) or cube.shape!=(256,256,5) or not np.isfinite(cube).all() or not np.isfinite(refl).all():
                raise ValueError(f'Invalid input geometry/values: crop {crop.fid}, {stage}')
            error=float(np.abs(cube[...,2:5]-refl).mean())
            if error>.05:raise ValueError(f'RGB/RRENIR mismatch: {crop.fid}/{stage}, MAE={error}')
            alignment_errors.append(error)
    for row in band_manifest.itertuples():
        if row.stage in recs[0].history_stages:
            paths.add(STAGE5 / 'npy5' / f'{row.tag}.npy')
    implementation = [Path(__file__), Path(strict.__file__), Path(strict.original.__file__),
        ROOT / 'src/milho_experiment/temporal.py', ROOT / 'src/milho_experiment/gan_variants.py',
        ROOT / 'src/milho_experiment/season_cire.py',
        ROOT / 'src/milho_experiment/glcm_band_maps.py',
        *[ROOT / 'scripts' / p for p in ('run_pix2pix_ablation.py', 'run_glcm_band_gan.py',
             'select_glcm_band_maps.py', 'gerar_figuras_completas_20261113.py',
             'figura7_importancia_atributos.py', 'figura6_ablação_mapas_auxiliares.py')]]
    protocol = {'schema': 1, 'season': '2022/23', 'target_stage': 'R5',
        'history_stages': list(recs[0].history_stages), 'epochs': 2000, 'seeds': list(SEEDS),
        'targets': list(TARGETS), 'n_field_units': len(recs), 'n_image_crops': len(crops),
        'validation': 'four outer blocks; strict inner selection and fold-local GAN cross-fitting',
        'aggregation': 'mean of two per-crop attribute vectors before fitting or scoring regressors',
        'regression_test': 'real R5 for real, synthetic and hybrid training scenarios',
        'parcel131_correction': False, 'architecture_ablation': False,
        'cire_policy': POLICY_2223,
        'generator': 'Pix2Pix U-Net256', 'batch_size': 4, 'crop_size': 256,
        'optimizer': {'name':'Adam','lr':2e-4,'betas':[.5,.999]},
        'baseline_loss': 'vanilla + 100 L1',
        'variant_selection': 'baseline vs robust, then adversarial losses, then winning multiscale variants; training blocks only',
        'auxiliary_selection': 'history-only per-outer-fold GLCM band and auxiliary selection',
        'source_stage4': str(STAGE4), 'source_5band': str(STAGE5),
        'max_history_5band_rrenir_mae': max(alignment_errors),
        'table_sha256': sha(TABLE), 'manifest_sha256': sha(STAGE4 / 'manifest.csv'),
        'inputs': {str(p): sha(p) for p in sorted(paths)},
        'implementation': {str(p.relative_to(ROOT)): sha(p) for p in implementation},
        'torch': torch.__version__, 'numpy': np.__version__,
        'cuda_allocator': os.environ['PYTORCH_ALLOC_CONF'], 'cudnn_enabled': False}
    manifest = out / 'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError('Existing 22/23 run has different data or implementation; do not mix caches')
    strict.write_json(manifest, protocol)
    pd.DataFrame([dict(fid=r.fid, block=r.block, dose=r.dose_n,
        crop_fids=','.join(str(m.fid) for m in crop_records([r])),
        biomass=r.biomass, productivity=r.productivity) for r in recs]).to_csv(out / 'field_units.csv', index=False)
    return recs


def real_bundle(recs, out):
    cache = out / 'real_features.npz'
    if cache.exists():
        with np.load(cache) as data:
            return {r.fid: {k: data[f'{r.fid}_{k}'].copy() for k in ('H','T')} for r in recs}
    result = {}
    for r in recs:
        vectors = []
        for member in crop_records([r]):
            history, target = load_record(member)
            vectors.append({'H':np.concatenate([strict.original._feature_vector(a) for a in history]),
                            'T':strict.original.target_feature_vector(r,member,target)})
        result[r.fid] = {k:np.mean([v[k] for v in vectors],axis=0) for k in ('H','T')}
    np.savez_compressed(cache, **{f'{fid}_{k}':v for fid, bundle in result.items() for k,v in bundle.items()})
    return result


def baseline_path(out, target):
    return out / 'baseline' / target.lower()


def real_baseline(recs, out):
    bundle = real_bundle(recs, out)
    for target in TARGETS:
        dest = baseline_path(out, target)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / 'oof_predictions.csv'
        rows = pd.read_csv(path).to_dict('records') if path.exists() else []
        for seed in SEEDS:
            for outer in (1,2,3,4):
                if any(r['seed']==seed and r['outer_block']==outer and r['scenario']=='augment_real' for r in rows):
                    continue
                train = [r for r in recs if r.block!=outer]
                test = [r for r in recs if r.block==outer]
                x = np.stack([bundle[r.fid]['T'] for r in train])
                y = np.array([r.target(target) for r in train])
                folds = []
                for held in sorted({r.block for r in train}):
                    use = np.array([r.block!=held for r in train])
                    folds.append((x[use], y[use], x[~use], y[~use]))
                model, details = strict.select_regression(x, y, folds, seed=seed+outer, n_jobs=4)
                pred = model.predict(np.stack([bundle[r.fid]['T'] for r in test])).ravel()
                strict.write_json(dest / f'selection_strict_augment_real_o{outer}_s{seed}.json',details)
                rows += [dict(arm='strict', scenario='augment_real', seed=seed, outer_block=outer,
                              fid=r.fid, y=r.target(target), prediction=float(p)) for r,p in zip(test,pred)]
                pd.DataFrame(rows).to_csv(path,index=False)
                stamp(out, 'real_baseline', target=target, seed=seed, outer_block=outer)
    parts = []
    for target in TARGETS:
        frame = pd.read_csv(baseline_path(out,target) / 'oof_predictions.csv')
        frame = frame[frame.scenario=='augment_real'].groupby(['fid','outer_block','y'],as_index=False).prediction.mean()
        parts.append(dict(target=target, scenario='augment_real', n=len(frame), **strict.metrics(frame)))
    pd.DataFrame(parts).to_csv(out / 'real_baseline_summary.csv',index=False)
    stamp(out,'real_baseline_complete')
    print(pd.DataFrame(parts).to_string(index=False),flush=True)


def wait_gpu(out):
    """Resident inference services may coexist; do not start during heavy GPU use."""
    while True:
        result = subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu',
                                           '--format=csv,noheader,nounits'],text=True)
        free, utilization = map(int, result.strip().splitlines()[0].split(','))
        if free >= 12*1024 and utilization < 30:
            return
        stamp(out, 'waiting_gpu', free_mib=free, utilization_percent=utilization)
        time.sleep(30)


def run_baselines(out):
    for target in TARGETS:
        dest = baseline_path(out,target)
        if (dest / 'completion.json').exists():
            continue
        options = ['--season','2223','--stage4',str(STAGE4),'--table',str(TABLE),
                   '--strict-only','--target',target,'--out',str(dest),'--epochs','2000',
                   '--seeds','7','11','23','--device','cuda','--n-jobs','4']
        if target == 'Produtividade':
            options += ['--reuse-gan-run', str(baseline_path(out,'Biomassa'))]
        strict.run(strict.parser().parse_args(options))


def run_variants(out):
    module = load_script('run_pix2pix_ablation')
    from types import SimpleNamespace
    args = SimpleNamespace(out=out/'pix2pix_ablation', season='2223', stage4=STAGE4, table=TABLE,
        baseline_biomass=baseline_path(out,'Biomassa'), baseline_productivity=baseline_path(out,'Produtividade'),
        reference_biomass=out, reference_productivity=out, device='cuda', n_jobs=4)
    module.run_variant(args,'robust'); module.assemble(args,'robust')
    for variant in ('hinge','lsgan'):
        module.run_variant(args,variant)
    module.assemble(args,'loss')
    required = {'multiscale_'+('vanilla' if choice=='robust' else choice)
        for target in TARGETS for outer in (1,2,3,4)
        if (choice:=module.choose_for_outer(args,target,outer,stage='loss')) != 'baseline'}
    for variant in sorted(required):
        module.run_variant(args,variant)
    module.assemble(args,'multiscale')


def environment(out):
    env = {**os.environ,'ABC_SEASON':'2223','ABC_STAGE4':str(STAGE4),'ABC_TABLE':str(TABLE),
        'ABC_STAGE5':str(STAGE5),'ABC_GLCM_MAPS':str(out/'glcm_selection/maps'),
        'ABC_GLCM_RANK':str(out/'glcm_selection/attribute_ranking.csv'),
        'ABC_BASELINE_FEATURES':str(baseline_path(out,'Biomassa')/'features'),
        'ABC_FIGURES_SEASON':'2223','ABC_FIGURES_STAGE4':str(STAGE4),'ABC_FIGURES_TABLE':str(TABLE),
        'ABC_FIGURES_RUN':str(out/'pix2pix_ablation'), 'ABC_FIGURES_DEVICE':'cuda',
        'ABC_FIGURE6_INPUT':str(out/'glcm_gan/figure6_data.csv'),
        'ABC_FIGURES_CIRE_POLICY':json.dumps(POLICY_2223),
        'FIGURES_OUT':str(ROOT/'artifacts/analysis/temporal_visual_comparison/2223_r5_replication')}
    env['FIGURES_CORRECTION_NOTE']='Safra 22/23 · CIrededge real R5: 13 pixels inválidos excluídos nos recortes 2, 12 e 13; demais atributos e sintéticos preservados.'
    return env


def child(out, script, *args):
    stamp(out, script, arguments=list(args))
    subprocess.run([sys.executable,str(ROOT/'scripts'/f'{script}.py'),*map(str,args)],
                   cwd=ROOT,env=environment(out),check=True)


def notebook(out):
    import nbformat as nb
    book = nb.v4.new_notebook(cells=[
        nb.v4.new_markdown_cell('# GANs — safra 2022/23\n\nV8 + V11 + V18 + R2 → R5. '
            '24 unidades bloco+dose; dois recortes por unidade. Real, sintético e híbrido '
            'descrevem o treino dos regressores; o teste externo usa R5 real.\n\n'
            'Este notebook apenas consulta arquivos; não inicia treinos.'),
        nb.v4.new_code_cell(f'''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown, Image
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'pyproject.toml').exists())
RUN = ROOT / {str(out.relative_to(ROOT))!r}
display(pd.DataFrame([json.loads((RUN/'status.json').read_text())]))
if (RUN/'real_baseline_summary.csv').exists(): display(pd.read_csv(RUN/'real_baseline_summary.csv'))
if (RUN/'summary.csv').exists(): display(pd.read_csv(RUN/'summary.csv'))
if (RUN/'RELATORIO.md').exists(): display(Markdown((RUN/'RELATORIO.md').read_text()))'''),
        nb.v4.new_code_cell('''FIGURES = ROOT/'artifacts/analysis/temporal_visual_comparison/2223_r5_replication'
for path in sorted(FIGURES.glob('figura*.png')):
    display(Markdown(f'### {path.stem}'))
    display(Image(filename=str(path)))''')])
    book.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
    nb.validate(book)
    nb.write(book,ROOT/'Notebook_GANs_2223.ipynb')


def finalize(out):
    source=out/'pix2pix_ablation'
    summary=pd.read_csv(source/'summary_multiscale.csv')
    frame=pd.read_csv(source/'oof_selected_multiscale.csv')
    if len(frame)!=432 or frame.duplicated(['target','scenario','seed','fid']).any():
        raise ValueError('Incomplete/duplicated 22/23 OOF predictions')
    summary.to_csv(out/'summary.csv',index=False)
    figures=Path(environment(out)['FIGURES_OUT'])
    names=('figura1_temporal','figura2_reconstrucao','figura3_atributos','figura4_cenarios',
           'figura5_ganho','figura6_mapas_auxiliares','figura7_importancia_atributos')
    required=[figures/f'{name}.{ext}' for name in names for ext in ('png','pdf','svg')]
    if not all(p.is_file() and p.stat().st_size>100 for p in required):
        raise ValueError('The complete package requires figures 1–7 in PNG/PDF/SVG')
    lines=['# Replicação R5 — safra 2022/23','',
        '24 unidades de campo em quatro blocos; 48 recortes. Os atributos dos dois recortes '
        'são promediados antes da regressão. V8+V11+V18+R2 → R5, 2.000 épocas e sementes 7/11/23.',
        'O teste externo usa R5 real em todos os cenários. Não foi aplicada a correção da parcela 131 de 23/24.',
        'A auditoria própria de 22/23 excluiu 13 pixels somente de CIrededge real R5 nos recortes 2, 12 e 13. '
        'Análise exploratória após inspeção do baseline bruto; originais preservados em 2223_r5_replication_raw_cire_diagnostic.',
        '', '| Alvo | Treino | R² | RMSE | MAE |','|---|---|---:|---:|---:|']
    labels={'augment_real':'Real baseline','augment_synthetic':'Sintético','augment_hybrid':'Híbrido'}
    for r in summary[summary.scenario.isin(labels)].itertuples():
        lines.append(f'| {r.target} | {labels[r.scenario]} | {r.r2:.4f} | {r.rmse:.2f} | {r.mae:.2f} |')
    lines += ['','## Ganho pareado do híbrido']
    for r in summary[summary.scenario=='hybrid_minus_real'].itertuples():
        lines.append(f'- {r.target}: ΔR²={r.r2:+.4f}; IC95% [{r.ci95_low:+.4f}; {r.ci95_high:+.4f}].')
    lines += ['','Seleção das variantes e dos regressores restrita aos blocos de treino. '
        'ICs por bootstrap pareado de parcelas dentro de bloco, condicionais às predições; '
        'sem retreinamento no bootstrap e sem correção de comparações múltiplas.',
        '',f'Figuras 1–7: `{figures.relative_to(ROOT)}`. Figura 6 é a ablação separada dos mapas auxiliares.',
        'Figuras 1 e 2 mostram um recorte representativo de cada unidade; figuras 3–7 usam unidades agregadas.']
    (out/'RELATORIO.md').write_text('\n'.join(lines)+'\n')
    strict.write_json(out/'completion.json',{'complete':True,'season':'2223','n_field_units':24,
        'figures':{str(p.relative_to(ROOT)):sha(p) for p in required},'summary_sha256':sha(out/'summary.csv')})
    stamp(out,'complete')


def _main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','real-baseline','all','finalize'])
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args();out=args.out.resolve()
    torch.set_num_threads(4);torch.backends.cudnn.enabled=False
    recs=prepare(out)
    stamp(out,'prepared',n_field_units=len(recs),n_image_crops=len(crop_records(recs)))
    notebook(out)
    if args.command=='prepare':return
    if args.command=='finalize':finalize(out);return
    real_baseline(recs,out)
    if args.command=='real-baseline':return
    if (out/'completion.json').exists():stamp(out,'complete');return
    with (ROOT/'artifacts/runs/.generator_ablation_gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        wait_gpu(out)
        # The queue checks memory before each image-only training unit.
        train=strict.original.train_gan
        def scheduled_train(*a,**kw):
            wait_gpu(out)
            return train(*a,**kw)
        strict.original.train_gan=scheduled_train
        stamp(out,'baseline_gan_and_regression')
        run_baselines(out)
        stamp(out,'pix2pix_loss_ablation')
        run_variants(out)
        selection=out/'glcm_selection'
        if not (selection/'prepare.json').exists():child(out,'select_glcm_band_maps','prepare','--out',selection,'--device','cuda')
        if not (selection/'attribute_ranking.csv').exists():child(out,'select_glcm_band_maps','rank','--out',selection)
        child(out,'run_glcm_band_gan','--out',out/'glcm_gan','--device','cuda')
        child(out,'gerar_figuras_completas_20261113')
        finalize(out)


def main():
    try:
        _main()
    except Exception as error:
        import traceback
        out=(Path(sys.argv[sys.argv.index('--out')+1]).resolve() if '--out' in sys.argv else DEFAULT_OUT)
        out.mkdir(parents=True,exist_ok=True)
        (out/'failure.txt').write_text(traceback.format_exc())
        stamp(out,'failed',reason=repr(error))
        raise


if __name__=='__main__':main()
