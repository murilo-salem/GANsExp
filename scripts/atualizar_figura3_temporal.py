"""Compara atributos reais e sintéticos R5 usando caches auditados de cada fold."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from milho_experiment.temporal import build_records
from milho_experiment.pipeline.stage_06_datasets.stage6_features_ortho import parcel_features

root=Path(__file__).resolve().parents[1]
out=root/'artifacts/analysis/temporal_visual_comparison'
features=root/'artifacts/runs/2324_strict_gan_regression_e2000/results/features'
records=build_records(root/'artifacts/archive/legacy/pipeline/stage4_2324',root/'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx','R5')
names=sorted(parcel_features(np.ones((16,16,3),dtype=np.float32)))
attrs=['NDVI','NDRE','SAVI','CIrededge','glcm_correlation','glcm_homogeneity']
rows=[]
for r in records:
    blocks='-'.join(str(b) for b in range(1,5) if b!=r.block)
    for seed in (7,11,23):
        prefix=features/f'blocks{blocks}_s{seed}_e2000'
        meta=json.loads(prefix.with_suffix('.json').read_text())
        assert r.fid not in meta['train_fids'] and r.block not in meta['train_blocks']
        with np.load(prefix.with_suffix('.npz')) as data:
            real=data[f'{r.fid}_T']; fake=data[f'{r.fid}_S']
            for attr in attrs:
                idx=names.index(attr)
                rows.append(dict(fid=r.fid,bloco=r.block,semente=seed,atributo=attr,real=float(real[idx]),sintetico=float(fake[idx])))
raw=pd.DataFrame(rows)
raw.to_csv(out/'figura3_atualizada_pares_sementes.csv',index=False)
paired=raw.groupby(['fid','bloco','atributo'],as_index=False)[['real','sintetico']].mean()
paired.to_csv(out/'figura3_atualizada_pares.csv',index=False)
fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
metrics=[]
for ax,attr in zip(axes.flat,attrs):
    d=paired[paired.atributo==attr].dropna(); x=d.real.to_numpy(); y=d.sintetico.to_numpy()
    for block,color in enumerate(['#4c78a8','#f58518','#54a24b','#b279a2'],1):
        p=d[d.bloco==block]; ax.scatter(p.real,p.sintetico,s=28,color=color,label=f'Bloco {block}',alpha=.85)
    low=min(x.min(),y.min()); high=max(x.max(),y.max()); margin=max((high-low)*.08,1e-5); low-=margin;high+=margin
    ax.plot([low,high],[low,high],ls='--',lw=1,color='#555');ax.set_xlim(low,high);ax.set_ylim(low,high);ax.set_aspect('equal',adjustable='box')
    r=float(np.corrcoef(x,y)[0,1]); mae=float(np.mean(np.abs(x-y))); r2=float(1-np.sum((x-y)**2)/np.sum((x-x.mean())**2))
    metrics.append(dict(atributo=attr,n=len(d),pearson_r=r,r2=r2,mae=mae))
    ax.set_title(attr.replace('glcm_','GLCM '));ax.set_xlabel('Real');ax.set_ylabel('Sintético');ax.grid(alpha=.18)
    ax.text(.04,.96,f'r = {r:.2f}\nMAE = {mae:.3f}',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
fig.suptitle('Atributos reais e sintéticos por parcela · R5',fontsize=15,weight='bold')
fig.text(.5,-.12,'24 parcelas · GAN treinada sem o bloco da parcela avaliada · 2.000 épocas\nCada ponto: média dos atributos sintéticos das sementes 7, 11 e 23; linha tracejada: concordância 1:1.',ha='center',fontsize=9)
for ext in ['png','svg','pdf']:fig.savefig(out/f'figura3_atributos_atualizada.{ext}',dpi=220,bbox_inches='tight')
pd.DataFrame(metrics).to_csv(out/'figura3_atualizada_metricas.csv',index=False)
