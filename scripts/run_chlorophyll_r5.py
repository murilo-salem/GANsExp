"""R5 chlorophyll: fixed baseline Pix2Pix, strict nested block CV, both seasons.

Reuse image-only GANs, including unlabelled images in training blocks. Never
reuse biomass/productivity regressor or architecture selection decisions.
"""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from milho_experiment.temporal import build_season_records, paired_stratified_bootstrap_delta, load_record
from milho_experiment.indices import rrenir_indices
from milho_experiment.pipeline.stage_08_scenarios import strict_gan_regression as strict

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    '2223': 'artifacts/runs/2223_r5_replication/baseline/biomassa/features',
    '2324': 'artifacts/runs/2324_parcel131_only/variants/baseline/biomassa/features',
}

def valid_real_cire(records, out):
    overrides, audit = {}, []
    names = sorted(strict.original.parcel_features(np.ones((16,16,3), np.float32)))
    position = names.index('CIrededge')
    for record in records:
        history, target = load_record(record)
        for kind, images in [('H', history), ('T', [target])]:
            for index, image in enumerate(images):
                indices = rrenir_indices(image)
                mask = indices['NDVI'] > .3
                if mask.sum() < 200:
                    mask = np.ones(image.shape[:2], bool)
                valid = (np.isfinite(image[...,1]) & (image[...,1] > 0) &
                         np.isfinite(image[...,2]) & np.isfinite(indices['CIrededge']))
                bad = mask & ~valid
                if bad.any():
                    if not (mask & valid).any():
                        raise ValueError('No valid CIrededge pixels')
                    value = float(indices['CIrededge'][mask & valid].mean())
                    overrides[(record.fid, kind, index * len(names) + position)] = value
                    np.save(out / f'excluded_{record.fid}_{kind}_{index}.npy', bad)
                    audit.append(dict(fid=record.fid,kind=kind,index=index,invalid_pixels=int(bad.sum()),
                                      original=float(indices['CIrededge'][mask].mean()),corrected=value))
    pd.DataFrame(audit).to_csv(out/'real_cire_correction_audit.csv',index=False)
    return overrides


class CachedFeatures:
    def __init__(self, records, source, seed, overrides=None):
        self.records, self.source, self.seed = records, source, seed
        self.audit, self.memory = [], {}
        self.overrides = overrides or {}

    def evaluation(self, train, validation):
        blocks = sorted({r.block for r in train})
        key = 'blocks' + '-'.join(map(str, blocks)) + f'_s{self.seed}_e2000'
        prefix = self.source / key
        metadata = json.loads(prefix.with_suffix('.json').read_text())
        expected = sorted(r.fid for r in self.records if r.block in blocks)
        assert metadata['train_fids'] == expected
        assert metadata['train_blocks'] == blocks
        assert not set(expected) & {r.fid for r in validation}
        if key not in self.memory:
            with np.load(prefix.with_suffix('.npz')) as z:
                self.memory[key] = {int(fid): {k: z[f'{fid}_{k}'].copy() for k in ('H','T','S')} for fid in z['fids']}
            for (fid, kind, index), value in self.overrides.items():
                if fid in self.memory[key]:
                    self.memory[key][fid][kind][index] = value
        # strict_folds checks the labelled subset; keep full GAN training IDs separately.
        self.audit.append(dict(train_fids=sorted(r.fid for r in train),
            gan_train_fids=expected, evaluation_fids=sorted(r.fid for r in validation),
            cache=str(prefix), sha256=hashlib.sha256(prefix.with_suffix('.npz').read_bytes()).hexdigest()))
        return {r.fid:self.memory[key][r.fid] for r in validation}

    def crossfit(self, records):
        result = {}
        for held in sorted({r.block for r in records}):
            result.update(self.evaluation([r for r in records if r.block != held], [r for r in records if r.block == held]))
        return result


def run(season, jobs, valid_cire=False):
    if valid_cire and season != '2324':
        raise ValueError('Real pixel correction is scoped to season 2324')
    out = ROOT / 'artifacts/runs' / (f'{season}_chlorophyll_r5' + ('_valid_real_cire' if valid_cire else ''))
    out.mkdir(parents=True, exist_ok=True)
    table = ROOT / f'data/raw/safra_20{season[:2]}_20{season[2:]}/field/parametros_{season}_normalizado.xlsx'
    stage = ROOT / ('artifacts/runs/2223_stage4_phenology/results' if season=='2223' else 'artifacts/archive/legacy/pipeline/stage4_2324')
    all_records = build_season_records(stage, table, season=season)
    records = [r for r in all_records if np.isfinite(r.target('CHL_total'))]
    source = ROOT / SOURCES[season]
    overrides = valid_real_cire(all_records, out) if valid_cire else {}
    strict.write_json(out/'protocol.json', dict(target='CHL_total', season=season, n=len(records),
        excluded=[dict(fid=r.fid, block=r.block, dose_n=float(r.dose_n)) for r in all_records if r not in records],
        seeds=[7,11,23], gan='fixed baseline Pix2Pix 2000 epochs; no target-dependent architecture selection',
        source=str(source), valid_real_cire=valid_cire,
        correction='Exclude nonfinite/nonpositive RedEdge or nonfinite NIR/CIrededge in original NDVI mask; real only' if valid_cire else 'Inherited parcel131-only correction',
        table_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        missing_labels='Excluded from regression only; image-only GAN uses all images of training blocks',
        regression='Original full PLSR/ElasticNet/ExtraTrees grid; nested block CV; no dose predictor',
        external_test='Real R5 in all scenarios', interpretation='Exploratory; inherited audited real CIrededge corrections'))
    path = out/'oof_predictions.csv'
    rows = pd.read_csv(path).to_dict('records') if path.exists() else []
    for seed in (7,11,23):
        features = CachedFeatures(all_records, source, seed, overrides)
        for outer in (1,2,3,4):
            train = [r for r in records if r.block != outer]
            test = [r for r in records if r.block == outer]
            for scenario in strict.SCENARIOS:
                if sum(r['seed']==seed and r['outer_block']==outer and r['scenario']==scenario for r in rows)==len(test):
                    continue
                train_bundle, test_bundle = features.crossfit(train), features.evaluation(train,test)
                x,y,_,xt = strict.original.scenario_matrices(scenario,train,test,train_bundle,test_bundle,'CHL_total',False)
                audit=[]
                folds = strict.strict_folds(train,features,scenario,'CHL_total',audit)
                model,details = strict.select_regression(x,y,folds,seed=seed+outer,n_jobs=jobs)
                strict.write_json(out/f'selection_{scenario}_o{outer}_s{seed}.json', details)
                strict.write_json(out/f'isolation_{scenario}_o{outer}_s{seed}.json', audit)
                rows.extend(dict(seed=seed,outer_block=outer,scenario=scenario,fid=r.fid,y=r.chlorophyll,prediction=float(p)) for r,p in zip(test,model.predict(xt).ravel()))
                pd.DataFrame(rows).to_csv(path,index=False)
                print(season,seed,outer,scenario,details['model'],flush=True)
    frame=pd.DataFrame(rows)
    assert len(frame)==len(records)*9 and not frame.duplicated(['seed','scenario','fid']).any()
    ensemble=frame.groupby(['fid','outer_block','y','scenario'],as_index=False).prediction.mean()
    ensemble.to_csv(out/'oof_ensemble.csv',index=False)
    summary=[dict(scenario=s,n=len(d),**strict.metrics(d)) for s,d in ensemble.groupby('scenario')]
    wide=ensemble.pivot(index=['fid','outer_block','y'],columns='scenario',values='prediction').reset_index()
    lo,hi=paired_stratified_bootstrap_delta(wide.y,wide.augment_real,wide.augment_hybrid,wide.outer_block)
    summary.append(dict(scenario='hybrid_minus_real',n=len(wide),r2=strict.metrics(ensemble[ensemble.scenario=='augment_hybrid'])['r2']-strict.metrics(ensemble[ensemble.scenario=='augment_real'])['r2'],ci95_low=lo,ci95_high=hi))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,s in zip(axs,strict.SCENARIOS):
        d=ensemble[ensemble.scenario==s]
        ax.scatter(d.y,d.prediction,c=d.outer_block,cmap='tab10')
        limits=[min(d.y.min(),d.prediction.min()),max(d.y.max(),d.prediction.max())]
        ax.plot(limits,limits,'k--');ax.set(title={'augment_real':'Real','augment_synthetic':'Sintético','augment_hybrid':'Híbrido'}[s]+f" · R²={strict.metrics(d)['r2']:.3f}",xlabel='Clorofila observada (CHL_total)',ylabel='Clorofila predita')
    fig.suptitle(f'R5 · {season[:2]}/{season[2:]} · validação externa por bloco');fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(out/f'chlorophyll_oof.{ext}',dpi=180)
    plt.close(fig)
    text=f'# Clorofila R5 · {season}\n\n{len(records)} unidades; sementes 7/11/23; Pix2Pix básico fixo. Seleção estrita dos regressores, sem dose. Teste com R5 real nos três cenários.\n\n'
    if valid_cire:
        text+='CIrededge real recalculado com RedEdge finito e positivo, NIR e índice finitos, preservando a máscara NDVI. Correções somente nas parcelas 130 (1 pixel) e 131 (5 pixels); sintéticos preservados. Reanálise exploratória após diagnóstico dos erros externos.\n\n'
    text+=pd.DataFrame(summary).to_csv(index=False)
    text+='\nIC95% exploratório por bootstrap pareado de unidades dentro de bloco; sem retreinamento. A seleção de variantes GAN e a ablação de mapas não integram esta execução.\n'
    (out/'RELATORIO.md').write_text(text)
    strict.write_json(out/'completion.json',dict(n_predictions=len(frame),n_units=len(records)))
    print(pd.DataFrame(summary).to_string(index=False),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--season',nargs='+',choices=list(SOURCES),default=list(SOURCES));ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--valid-real-cire', action='store_true')
    args=ap.parse_args()
    for season in args.season:run(season,args.jobs,args.valid_real_cire)
