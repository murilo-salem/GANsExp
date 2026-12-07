"""Fresh chlorophyll GAN queue: both seasons, 2000 epochs, strict selection, maps.

No links or imports of GAN weights from other agronomic targets. Completed
models of this queue are resumed; interrupted models restart from epoch zero.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from milho_experiment.temporal import build_season_records, crop_records, load_record
from milho_experiment.indices import rrenir_indices
from milho_experiment.pipeline.stage_08_scenarios import strict_gan_regression as strict
import run_pix2pix_ablation as pix

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'artifacts/runs/chlorophyll_r5_fresh'


def stamp(out, phase, **values):
    strict.write_json(out/'status.json',dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(),**values))
    print(phase,values,flush=True)


def inputs(season):
    stage=ROOT/('artifacts/archive/legacy/pipeline/stage4_2324' if season=='2324' else 'artifacts/runs/2223_stage4_phenology/results')
    bands=ROOT/('artifacts/runs/2324_5band_features/results' if season=='2324' else 'artifacts/archive/legacy/pipeline/band5_2223')
    table=ROOT/f'data/raw/safra_20{season[:2]}_20{season[2:]}/field/parametros_{season}_normalizado.xlsx'
    return stage,bands,table


def prepare(out, seasons):
    out.mkdir(parents=True,exist_ok=True)
    for season in seasons:
        stage,bands,table=inputs(season)
        assert (bands/'manifest.csv').is_file()
        records=build_season_records(stage,table,season=season)
        labelled=[r for r in records if np.isfinite(r.target('CHL_total'))]
        assert len(labelled)==(23 if season=='2223' else 24)
        audit=[]
        for r in crop_records(records):
            history,target=load_record(r)
            for name,image in zip((*r.history_stages,'R5'),(*history,target)):
                if not np.isfinite(image).all():raise ValueError(f'Nonfinite image {season}/{r.fid}/{name}')
                idx=rrenir_indices(image);mask=idx['NDVI']>.3
                if mask.sum()<200:mask=np.ones(image.shape[:2],bool)
                invalid=mask&((image[...,1]<=0)|~np.isfinite(idx['CIrededge']))
                audit.append(dict(fid=r.fid,stage=name,invalid_cire_pixels=int(invalid.sum())))
        dest=out/season;dest.mkdir(exist_ok=True)
        pd.DataFrame(audit).to_csv(dest/'pixel_audit.csv',index=False)
        protocol=dict(season=season,target='CHL_total',epochs=2000,seeds=[7,11,23],batch_size=4,
            n_units=len(labelled),labelled_fids=[r.fid for r in labelled],
            excluded=[dict(fid=r.fid,block=r.block,dose_n=float(r.dose_n)) for r in records if not np.isfinite(r.chlorophyll)],
            stage4=str(stage),stage5=str(bands),table=str(table),
            table_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
            fresh_training=True,reuse_other_targets=False,
            correction='valid real R5 CIrededge, 130 and 131' if season=='2324' else 'audited real R5 CIrededge, crops 2/12/13',
            missing_labels='Excluded from GAN and regression',
            validation='4 outer blocks; strict fold-local GAN cross-fitting and inner regressor selection; no dose',
            selection='baseline vs robust; vanilla/hinge/LSGAN; required multiscale; mean inner hybrid R2 over 3 seeds',
            maps='Training-block band/map selection; fixed ExtraTrees comparison without/with maps',
            external_test='Real R5 in all real/synthetic/hybrid regression scenarios',
            interpretation='Exploratory, CIrededge validity correction defined after prior error inspection')
        p=dest/'protocol.json'
        if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError(f'Protocol changed: {p}')
        strict.write_json(p,protocol)
    stamp(out,'prepared',seasons=seasons)


def wait_gpu(out):
    while True:
        status=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        free,util=map(int,status.splitlines()[0].split(','))
        if free>=12288 and util<30:return
        stamp(out,'waiting_gpu',free_mib=free,utilization_percent=util)
        time.sleep(30)


def child(script, env, *arguments):
    subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,arguments)],cwd=ROOT,env=env,check=True)


def finalize(dest):
    selected=pd.read_csv(dest/'pix2pix_ablation/oof_selected_multiscale.csv')
    ensemble=selected.groupby(['scenario','fid','outer_block','y'],as_index=False).prediction.mean()
    ensemble.to_csv(dest/'oof_ensemble.csv',index=False)
    summary=pd.read_csv(dest/'pix2pix_ablation/summary_multiscale.csv')
    summary.to_csv(dest/'summary.csv',index=False)
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,scenario in zip(axes,strict.SCENARIOS):
        frame=ensemble[ensemble.scenario==scenario]
        ax.scatter(frame.y,frame.prediction,c=frame.outer_block,cmap='tab10')
        lim=[min(frame.y.min(),frame.prediction.min()),max(frame.y.max(),frame.prediction.max())]
        ax.plot(lim,lim,'k--')
        label={'augment_real':'Real','augment_synthetic':'Sintético','augment_hybrid':'Híbrido'}[scenario]
        ax.set(title=f"{label} · R²={strict.metrics(frame)['r2']:.3f}",xlabel='CHL_total observado',ylabel='CHL_total predito')
    fig.suptitle(f'Clorofila R5 · safra {dest.name} · GANs retreinadas e seleção interna')
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(dest/f'chlorophyll_oof.{ext}',dpi=200)
    plt.close(fig)
    maps=pd.read_csv(dest/'glcm_gan/summary.csv')
    fig,ax=plt.subplots(figsize=(5,4));ax.bar(maps.arm,maps.r2);ax.set(ylabel='R² OOF',title=f'Clorofila R5 · {dest.name} · mapas auxiliares')
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(dest/f'maps_ablation.{ext}',dpi=200)
    plt.close(fig)
    protocol=json.loads((dest/'protocol.json').read_text())
    n=protocol['n_units']
    assert len(selected)==n*9 and not selected.duplicated(['scenario','seed','fid']).any()
    mapped=pd.read_csv(dest/'glcm_gan/oof_predictions.csv')
    assert len(mapped)==n*6 and not mapped.duplicated(['arm','seed','fid']).any()
    text=f'# Clorofila R5 · {dest.name}\n\nGANs retreinadas do zero, 2.000 épocas, sementes 7/11/23. {n} unidades de campo. Seleção de variantes e regressores dentro dos blocos de treino; teste externo com R5 real.\n\n'
    text+='## Real, sintético e híbrido\n\n'+summary.to_csv(index=False)
    text+='\n## Sem/com mapas\n\n'+maps.to_csv(index=False)
    text+='\nReanálise exploratória com correção de pixels inválidos de CIrededge real. IC95% por bootstrap pareado dentro de bloco, sem retreinamento; não confirma ganho quando inclui zero. A GAN aprende imagens; a clorofila orienta a seleção interna de variantes, mapas e regressores.\n'
    (dest/'RELATORIO.md').write_text(text)
    strict.write_json(dest/'completion.json',dict(n_units=n,n_selected_predictions=len(selected),n_map_predictions=len(mapped),completed_utc=datetime.now(timezone.utc).isoformat()))


def run(out,seasons):
    prepare(out,seasons)
    torch.set_num_threads(4);torch.backends.cudnn.enabled=False
    original_train=strict.original.train_gan
    def scheduled(*args,**kwargs):
        wait_gpu(out)
        return original_train(*args,**kwargs)
    strict.original.train_gan=scheduled
    with (ROOT/'artifacts/runs/.generator_ablation_gpu.lock').open('a') as lock:
        stamp(out,'waiting_queue_lock')
        fcntl.flock(lock,fcntl.LOCK_EX)
        for season in seasons:
            dest=out/season
            if (dest/'completion.json').exists():continue
            stage,bands,table=inputs(season)
            baseline=dest/'baseline/chl_total'
            stamp(out,'baseline_training',season=season)
            if not (baseline/'completion.json').exists():
                strict.run(strict.parser().parse_args(['--target','CHL_total','--season',season,'--stage4',str(stage),
                    '--table',str(table),'--out',str(baseline),'--strict-only','--device','cuda','--epochs','2000','--seeds','7','11','23','--n-jobs','4']))
            args=SimpleNamespace(out=dest/'pix2pix_ablation',targets=['CHL_total'],season=season,stage4=stage,table=table,
                baseline_chlorophyll=baseline,baseline_biomass=baseline,baseline_productivity=baseline,
                reference_chlorophyll=dest,reference_biomass=dest,reference_productivity=dest,device='cuda',n_jobs=4)
            stamp(out,'variant_training',season=season,variant='robust')
            pix.run_variant(args,'robust');pix.assemble(args,'robust')
            for variant in ('hinge','lsgan'):
                stamp(out,'variant_training',season=season,variant=variant)
                pix.run_variant(args,variant)
            pix.assemble(args,'loss')
            required={'multiscale_'+('vanilla' if choice=='robust' else choice) for outer in (1,2,3,4)
                      if (choice:=pix.choose_for_outer(args,'CHL_total',outer,stage='loss'))!='baseline'}
            for variant in sorted(required):
                stamp(out,'variant_training',season=season,variant=variant)
                pix.run_variant(args,variant)
            pix.assemble(args,'multiscale')
            selection=dest/'glcm_selection'
            env={**os.environ,'ABC_SEASON':season,'ABC_TARGETS':'CHL_total','ABC_STAGE4':str(stage),'ABC_STAGE5':str(bands),
                 'ABC_TABLE':str(table),'ABC_GLCM_MAPS':str(selection/'maps'),'ABC_GLCM_RANK':str(selection/'attribute_ranking.csv'),
                 'ABC_BASELINE_FEATURES':str(baseline/'features')}
            stamp(out,'map_selection',season=season)
            if not (selection/'prepare.json').exists():child('select_glcm_band_maps.py',env,'prepare','--out',selection,'--device','cuda')
            if not (selection/'attribute_ranking.csv').exists():child('select_glcm_band_maps.py',env,'rank','--out',selection)
            stamp(out,'map_training',season=season)
            child('run_glcm_band_gan.py',env,'--out',dest/'glcm_gan','--device','cuda')
            finalize(dest)
            stamp(out,'season_complete',season=season)
    strict.write_json(out/'completion.json',dict(seasons=seasons,completed_utc=datetime.now(timezone.utc).isoformat()))
    stamp(out,'complete',seasons=seasons)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','all']);ap.add_argument('--out',type=Path,default=DEFAULT)
    ap.add_argument('--seasons',nargs='+',choices=['2324','2223'],default=['2324','2223']);args=ap.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    try:
        if args.command=='prepare':prepare(out,args.seasons)
        else:run(out,args.seasons)
    except Exception as error:
        (out/'failure.txt').write_text(traceback.format_exc())
        stamp(out,'failed',reason=repr(error));raise

if __name__=='__main__':main()
