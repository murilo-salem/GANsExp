"""Avaliação externa da GAN R5 com atributos escolhidos por bloco e sem auxiliares.

Retomável: checkpoints e resultados por unidade (alvo/bloco/semente/braço).
"""
from pathlib import Path
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from milho_experiment.indices import norm01
from milho_experiment.temporal import build_season_records, crop_records, load_record
from milho_experiment.pipeline.stage_08_scenarios.stage12_temporal_gan_value import (
    train_gan, generate, feature_bundle,
)

ROOT=Path(__file__).resolve().parents[1]
STAGE4=Path(os.environ.get('ABC_STAGE4',ROOT/'artifacts/archive/legacy/pipeline/stage4_2324'))
TABLE=Path(os.environ.get('ABC_TABLE',ROOT/'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx'))
MAPS=Path(os.environ.get('ABC_GLCM_MAPS',ROOT/'artifacts/runs/2324_glcm_band_selection/results/maps'))
RANK=Path(os.environ.get('ABC_GLCM_RANK',ROOT/'artifacts/runs/2324_glcm_band_selection/results/attribute_ranking.csv'))
SEASON=os.environ.get('ABC_SEASON','2324')
TARGETS=tuple(os.environ.get('ABC_TARGETS','Biomassa,Produtividade').split(','))
OUT=ROOT/'artifacts/runs/2324_glcm_band_gan/results'


def source_fn(attrs):
    def build(record):
        history,_=load_record(record)
        blocks=[]
        for stage,refl in zip(record.history_stages,history):
            channels=[refl]
            for attr in attrs:
                if ':' in attr:
                    band,name=attr.split(':',1)
                    with np.load(MAPS/str(record.fid)/stage/f'{band}.npz') as file:
                        value=file[name].copy()
                else:
                    with np.load(MAPS/str(record.fid)/stage/'indices.npz') as file:
                        value=file[attr].copy()
                channels.append(norm01(value)[...,None])
            blocks.append(np.concatenate(channels,axis=-1))
        return np.concatenate(blocks,axis=-1).astype(np.float32)
    return build


def ssim(real,fake):
    # SSIM local por banda, janela uniforme 11×11, constantes para data_range=1.
    a=torch.from_numpy(real).permute(2,0,1)[None].float()
    b=torch.from_numpy(fake).permute(2,0,1)[None].float()
    mu_a=F.avg_pool2d(a,11,1,5);mu_b=F.avg_pool2d(b,11,1,5)
    va=F.avg_pool2d(a*a,11,1,5)-mu_a*mu_a
    vb=F.avg_pool2d(b*b,11,1,5)-mu_b*mu_b
    cov=F.avg_pool2d(a*b,11,1,5)-mu_a*mu_b
    value=((2*mu_a*mu_b+.01**2)*(2*cov+.03**2))/((mu_a*mu_a+mu_b*mu_b+.01**2)*(va+vb+.03**2))
    mask=np.any(real>1e-6,axis=-1)
    return float(value[0,:,mask].mean())


def fit_or_load(records, attrs, seed, checkpoint, device):
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    reference=os.environ.get('ABC_BASELINE_FEATURES')
    if reference and not attrs and not checkpoint.exists():
        blocks='-'.join(map(str,sorted({r.block for r in records})))
        source=Path(reference)/f'blocks{blocks}_s{seed}_e2000.pth'
        if not source.is_file():raise FileNotFoundError(source)
        checkpoint.symlink_to(source.resolve())
    if checkpoint.exists():
        payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if sorted(payload['train_fids'])!=sorted(r.fid for r in crop_records(records)):
            raise ValueError(f'Checkpoint com parcelas incompatíveis: {checkpoint}')
        if payload['epochs']!=2000 or payload['seed']!=seed:
            raise ValueError(f'Checkpoint incompatível: {checkpoint}')
    def progress(epoch, total):
        if epoch == 1 or epoch % 100 == 0 or epoch == total:
            (checkpoint.parent/'progress.json').write_text(json.dumps(dict(
                checkpoint=str(checkpoint),epoch=epoch,total=total,
                train_fids=[r.fid for r in records]))+'\n')
    return train_gan(records,(),epochs=2000,seed=seed,batch_size=4,device=device,
                     checkpoint=checkpoint,source_fn=source_fn(attrs),progress_callback=progress)


def run(out,device):
    all_records=build_season_records(STAGE4,TABLE,'R5',season=SEASON)
    ranking=pd.read_csv(RANK)
    for target in TARGETS:
        records=[r for r in all_records if np.isfinite(r.target(target))]
        if target=='CHL_total' and SEASON=='2324':
            from dataclasses import replace
            records=[replace(r,target_feature_policy='valid_real_r5_cire') for r in records]
        for outer in range(1,5):
            train=[r for r in records if r.block!=outer]
            test=[r for r in records if r.block==outer]
            chosen=ranking[(ranking.target==target)&(ranking.outer_block==outer)&ranking.selected].sort_values('step').candidate.tolist()
            for arm,attrs in (('sem_mapas',[]),('com_mapas',chosen)):
                for seed in (7,11,23):
                    unit=out/target/f'block{outer}'/arm/f'seed{seed}'
                    unit.mkdir(parents=True,exist_ok=True)
                    identity=dict(target=target,outer_block=outer,arm=arm,seed=seed,
                                  attrs=attrs,epochs=2000,train_fids=[r.fid for r in train],
                                  test_fids=[r.fid for r in test])
                    identity_path=unit/'identity.json'
                    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:
                        raise ValueError(f'Configuração alterada em {unit}')
                    identity_path.write_text(json.dumps(identity,indent=2)+'\n')
                    done=unit/'predictions.csv'
                    if done.exists(): continue
                    fakes_train={}
                    for held in sorted(set(r.block for r in train)):
                        subtrain=[r for r in train if r.block!=held]
                        heldout=[r for r in train if r.block==held]
                        generator=fit_or_load(subtrain,attrs,seed,unit/f'gan_without_block{held}.pth',device)
                        fakes_train.update(generate(generator,heldout,(),device,source_fn(attrs)))
                        del generator
                    generator=fit_or_load(train,attrs,seed,unit/'gan_external.pth',device)
                    fakes_test=generate(generator,test,(),device,source_fn(attrs))
                    del generator
                    train_bundle=feature_bundle(train,fakes_train)
                    test_bundle=feature_bundle(test,fakes_test)
                    x_real=np.stack([train_bundle[r.fid]['T'] for r in train])
                    x_fake=np.stack([train_bundle[r.fid]['S'] for r in train])
                    x_train=np.concatenate([x_real,x_fake])
                    y_train=np.tile([r.target(target) for r in train],2)
                    x_test=np.stack([test_bundle[r.fid]['T'] for r in test])
                    model=ExtraTreesRegressor(n_estimators=300,min_samples_leaf=4,
                                              random_state=seed+outer,n_jobs=1)
                    model.fit(x_train,y_train)
                    preds=model.predict(x_test)
                    rows=[]
                    for record,pred in zip(test,preds):
                        diagnostics=[]
                        for member in crop_records([record]):
                            _,real=load_record(member)
                            fake=fakes_test[member.fid]
                            mask=np.any(real>1e-6,axis=-1)
                            diagnostics.append((ssim(real,fake),float(np.mean(np.abs(real[mask]-fake[mask])))))
                        rows.append(dict(target=target,outer_block=outer,arm=arm,seed=seed,
                            fid=record.fid,y=record.target(target),prediction=float(pred),
                            ssim=float(np.mean([d[0] for d in diagnostics])),spectral_mae=float(np.mean([d[1] for d in diagnostics])),
                            attrs=','.join(attrs)))
                    pd.DataFrame(rows).to_csv(done,index=False)
                    (unit/'manifest.json').write_text(json.dumps(identity,indent=2)+'\n')
                    print('DONE',target,outer,arm,seed,flush=True)
    files=list(out.glob('*/block*/*/seed*/predictions.csv'))
    frame=pd.concat([pd.read_csv(path) for path in files],ignore_index=True)
    frame.to_csv(out/'oof_predictions.csv',index=False)
    ensemble=frame.groupby(['target','arm','fid','outer_block','y'],as_index=False).agg(
        prediction=('prediction','mean'),ssim=('ssim','mean'),spectral_mae=('spectral_mae','mean'))
    summary=[]
    for (target,arm),part in ensemble.groupby(['target','arm']):
        summary.append(dict(target=target,arm=arm,n_plots=len(part),r2=r2_score(part.y,part.prediction),
                            rmse=float(mean_squared_error(part.y,part.prediction)**.5),
                            mae=mean_absolute_error(part.y,part.prediction),
                            ssim=part.ssim.mean(),spectral_mae=part.spectral_mae.mean()))
    summary_frame=pd.DataFrame(summary)
    summary_frame.to_csv(out/'summary.csv',index=False)
    fig_rows=[]
    for row in summary_frame.itertuples(index=False):
        for metric,column in (('r2','r2'),('ssim','ssim')):
            fig_rows.append(dict(target=row.target,metric=metric,arm=row.arm,
                                 value=float(getattr(row,column)),n_plots=int(row.n_plots),
                                 protocol_id='glcm_band_nested_r5_e2000_v1'))
    pd.DataFrame(fig_rows).to_csv(out/'figure6_data.csv',index=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--device',default='cuda');args=ap.parse_args()
    if args.device.startswith('cuda'):
        # cuDNN 13/RTX 5090 caused native segfaults in this environment;
        # ATen CUDA kernels completed a 100-epoch validation run.
        torch.backends.cudnn.enabled=False
    run(args.out,torch.device(args.device))


if __name__=='__main__':main()
