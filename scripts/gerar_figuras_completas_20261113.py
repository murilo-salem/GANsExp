from pathlib import Path
import json, os, subprocess, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from milho_experiment.temporal import build_records, build_season_records, crop_records, load_record
from milho_experiment.pipeline.stage_06_datasets.stage6_features_ortho import parcel_features
from milho_experiment.pipeline.stage_08_scenarios.stage12_temporal_gan_value import train_gan, generate

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ.get('FIGURES_OUT', ROOT/'artifacts/analysis/temporal_visual_comparison/atualizadas_20261113'))
OUT.mkdir(parents=True,exist_ok=True)
RUN=Path(os.environ.get('ABC_FIGURES_RUN', ROOT/'artifacts/runs/2324_pix2pix_ablation'))
CHOICES=pd.read_csv(RUN/'choices_multiscale.csv')
SEASON=os.environ.get('ABC_FIGURES_SEASON','2324')
STAGE4=Path(os.environ.get('ABC_FIGURES_STAGE4',ROOT/'artifacts/archive/legacy/pipeline/stage4_2324'))
TABLE=Path(os.environ.get('ABC_FIGURES_TABLE',ROOT/'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx'))
RECORDS=build_season_records(STAGE4,TABLE,'R5',season=SEASON)
CORRECTION=SEASON=='2324' and (RUN/'protocol.json').exists()
CORRECTION_NOTE=os.environ.get('FIGURES_CORRECTION_NOTE','Correção restrita ao CIrededge real da parcela 131 em R5 · demais parcelas e sintéticos preservados' if CORRECTION else '')
NAMES=sorted(parcel_features(np.ones((16,16,3),dtype=np.float32)))
SEEDS=(7,11,23)

def save(fig,name):
 if CORRECTION_NOTE:
  fig.text(.5,-.13 if name=='figura3_atributos' else -.09,CORRECTION_NOTE,ha='center',fontsize=8)
 for ext in ('png','pdf','svg'): fig.savefig(OUT/f'{name}.{ext}',dpi=200,bbox_inches='tight')
 plt.close(fig)

def selected(record,target='Biomassa'):
 row=CHOICES[(CHOICES.target==target)&(CHOICES.outer_block==record.block)].iloc[0]
 return ROOT/row.source, row.chosen_variant

def model_for(record):
 run,variant=selected(record); train=[r for r in RECORDS if r.block!=record.block]
 blocks='-'.join(str(b) for b in sorted({r.block for r in train}))
 cp=run/'features'/f'blocks{blocks}_s7_e2000.pth'
 payload=torch.load(cp,map_location='cpu',weights_only=True)
 assert sorted(payload['train_fids'])==sorted(r.fid for r in crop_records(train))
 device=torch.device(os.environ.get('ABC_FIGURES_DEVICE','cpu'))
 options={}
 if os.environ.get('ABC_FIGURES_RUN'):
  metadata=json.loads((run/'experiment.json').read_text())
  torch.backends.cudnn.enabled=SEASON=='2324' and 'gan_variant' not in metadata
  if 'gan_variant' in metadata:
   from milho_experiment.gan_variants import GanVariant
   options['gan_variant']=GanVariant(**metadata['gan_variant'])
 model=train_gan(train,(),epochs=2000,seed=7,batch_size=4,device=device,checkpoint=cp,**options)
 return generate(model,[record],(),device)[record.fid], variant, cp

def false_color(a,lo,hi): return np.clip((a[..., [2,0,1]]-lo)/(hi-lo+1e-8),0,1)

examples=([next(r for r in RECORDS if r.fid==fid) for fid in (1,132)] if SEASON=='2324'
          else [next(r for r in RECORDS if r.block==b) for b in (1,4)])
samples=[]
for r in examples:
 history,real=load_record(r); fake,variant,cp=model_for(r)
 mask=np.any(real!=0,axis=-1); fake[~mask]=0
 samples.append((r,history,real,fake,mask,variant,cp))
fig,axes=plt.subplots(2,6,figsize=(15,5.7),layout='constrained')
for i,(r,history,real,fake,mask,variant,cp) in enumerate(samples):
 stack=np.concatenate([x[mask][:,[2,0,1]] for x in [*history,real]],axis=0);lo,hi=np.percentile(stack,[2,98],axis=0)
 for j,img in enumerate([*history,real,fake]):
  axes[i,j].imshow(false_color(img,lo,hi)); axes[i,j].axis('off')
 axes[i,0].set_ylabel(f'Parcela {r.fid} · bloco {r.block}')
 axes[i,0].text(.02,.04,f'Parcela {r.fid} · bloco {r.block}',transform=axes[i,0].transAxes,color='white',bbox=dict(facecolor='black',alpha=.65),fontsize=8)
 axes[i,5].text(.02,.04,variant,transform=axes[i,5].transAxes,color='white',bbox=dict(facecolor='black',alpha=.65),fontsize=8)
for ax,title in zip(axes[0],[f'{s} real' for s in RECORDS[0].history_stages]+['R5 real','R5 sintético']):ax.set_title(title)
fig.suptitle('Figura 1 · Histórico fenológico e geração de R5',weight='bold')
fig.supxlabel('Falsa-cor NIR/Red/RedEdge · GAN exclui o bloco da parcela · semente 7 · escala comum por parcela'
              + (' · recorte representativo da unidade bloco+dose' if SEASON=='2223' else ''),fontsize=9)
save(fig,'figura1_temporal')
fig,axes=plt.subplots(2,5,figsize=(14,6),layout='constrained'); rows=[]
for i,(r,h,real,fake,mask,variant,cp) in enumerate(samples):
 values=np.concatenate([real[mask][:,[2,0,1]],fake[mask][:,[2,0,1]]]);lo,hi=np.percentile(values,[2,98],axis=0)
 axes[i,0].imshow(false_color(real,lo,hi));axes[i,1].imshow(false_color(fake,lo,hi))
 error=np.abs(fake-real); error[~mask]=np.nan
 for b in range(3): im=axes[i,b+2].imshow(error[...,b],vmin=0,vmax=.5,cmap='magma')
 for ax in axes[i]:ax.set_xticks([]);ax.set_yticks([])
 axes[i,0].set_ylabel(f'Parcela {r.fid} · bloco {r.block}\n{variant}')
 rows.append(dict(fid=r.fid,block=r.block,variant=variant,checkpoint=str(cp),mae_red=float(np.nanmean(error[...,0])),mae_rededge=float(np.nanmean(error[...,1])),mae_nir=float(np.nanmean(error[...,2]))))
for ax,title in zip(axes[0],['R5 real','R5 sintético','Erro Red','Erro RedEdge','Erro NIR']):ax.set_title(title)
fig.colorbar(im,ax=axes[:,2:].ravel().tolist(),shrink=.7,label='Erro absoluto (normalizado)')
fig.suptitle('Figura 2 · Reconstrução espectral de R5',weight='bold');fig.supxlabel('Semente 7 · GAN treinada sem o bloco avaliado · máscara da parcela real',fontsize=9)
save(fig,'figura2_reconstrucao');pd.DataFrame(rows).to_csv(OUT/'figura2_dados.csv',index=False)
attrs=['NDVI','NDRE','SAVI','CIrededge','glcm_correlation','glcm_homogeneity']; rows=[]
for r in RECORDS:
 run,variant=selected(r); blocks='-'.join(str(b) for b in range(1,5) if b!=r.block)
 for seed in SEEDS:
  prefix=run/'features'/f'blocks{blocks}_s{seed}_e2000'
  meta=json.loads(prefix.with_suffix('.json').read_text()); assert r.fid not in meta['train_fids'] and r.block not in meta['train_blocks']
  with np.load(prefix.with_suffix('.npz')) as z:
   for attr in attrs:
    idx=NAMES.index(attr);rows.append(dict(fid=r.fid,block=r.block,seed=seed,variant=variant,attribute=attr,real=z[f'{r.fid}_T'][idx],synthetic=z[f'{r.fid}_S'][idx]))
raw=pd.DataFrame(rows);raw.to_csv(OUT/'figura3_dados_sementes.csv',index=False)
pairs=raw.groupby(['fid','block','attribute'],as_index=False)[['real','synthetic']].mean();pairs.to_csv(OUT/'figura3_dados.csv',index=False)
fig,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
for ax,attr in zip(axes.flat,attrs):
 d=pairs[pairs.attribute==attr].dropna()
 for b in range(1,5):
  q=d[d.block==b];ax.scatter(q.real,q.synthetic,s=25,label=f'Bloco {b}',alpha=.8)
 a=min(d.real.min(),d.synthetic.min());b=max(d.real.max(),d.synthetic.max());pad=max((b-a)*.08,1e-5);ax.plot([a-pad,b+pad],[a-pad,b+pad],'--',color='gray');ax.set_xlim(a-pad,b+pad);ax.set_ylim(a-pad,b+pad);ax.set_aspect('equal',adjustable='box');ax.set_title(attr);ax.set_xlabel('Real');ax.set_ylabel('Sintético');ax.grid(alpha=.2)
 extra=''
 if attr=='CIrededge' and (CORRECTION or SEASON=='2223'):
  ax.set_xscale('symlog',linthresh=1);ax.set_yscale('symlog',linthresh=1)
  ax.set_xlim(min(0,a),b*1.08);ax.set_ylim(min(0,a),b*1.08)
  ax.set_title('CIrededge · eixos symlog');extra='\nr/MAE na escala original'
 ax.text(.96 if extra else .04,.96,f"r = {np.corrcoef(d.real,d.synthetic)[0,1]:.2f}\nMAE = {np.mean(abs(d.real-d.synthetic)):.3f}"+extra,transform=ax.transAxes,ha='right' if extra else 'left',va='top',bbox=dict(facecolor='white',alpha=.8,edgecolor='none'),fontsize=8)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,-.02),ncol=4,frameon=False);fig.suptitle('Figura 3 · Concordância dos atributos em R5',weight='bold');fig.supxlabel('24 parcelas · média de três sementes · variantes selecionadas para biomassa',fontsize=9)
save(fig,'figura3_atributos')
summary=pd.read_csv(RUN/'summary_multiscale.csv'); summary.to_csv(OUT/'figura4_dados.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(10,4.8),layout='constrained'); labels=['Real','Sintético','Real +\nsintético'];sc=['augment_real','augment_synthetic','augment_hybrid']
for ax,target in zip(axes,['Biomassa','Produtividade']):
 data=summary[summary.target==target].set_index('scenario');vals=[data.loc[s,'r2'] for s in sc]; bars=ax.bar(labels,vals,color=['#4c78a8','#e7a33e','#168a72']);ax.bar_label(bars,fmt='%.3f',padding=3);ax.axhline(0,color='black',lw=.7);ax.set_title(target);ax.set_ylabel('R² externo');ax.grid(axis='y',alpha=.2)
fig.suptitle('Figura 4 · Cenários de treinamento dos regressores',weight='bold');fig.supxlabel('Teste externo com R5 real em todos os cenários · 24 parcelas · média das predições de três sementes',fontsize=9)
save(fig,'figura4_cenarios')
data=pd.read_csv(RUN/'oof_selected_multiscale.csv'); data=data[data.scenario.isin(['augment_real','augment_hybrid'])]; ens=data.groupby(['target','fid','outer_block','y','scenario'],as_index=False).prediction.mean(); rows=[]
fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained')
for ax,target in zip(axes,['Biomassa','Produtividade']):
 d=ens[ens.target==target].pivot(index=['fid','outer_block','y'],columns='scenario',values='prediction').reset_index();n=len(d);sst=((d.y-d.y.mean())**2).sum();d['contribuicao']=n*((d.y-d.augment_real)**2-(d.y-d.augment_hybrid)**2)/sst;d['target']=target;rows.append(d)
 rng=np.random.default_rng(2026)
 for b in range(1,5):
  q=d[d.outer_block==b];ax.scatter(b+rng.uniform(-.12,.12,len(q)),q.contribuicao,s=28,label=f'Bloco {b}')
 s=summary[(summary.target==target)&(summary.scenario=='hybrid_minus_real')].iloc[0];ax.errorbar(5,s.r2,yerr=[[s.r2-s.ci95_low],[s.ci95_high-s.r2]],fmt='D',color='black',capsize=5);ax.axhline(0,color='gray',lw=.8);ax.set_xticks([1,2,3,4,5],['1','2','3','4','ΔR²\nIC95%']);ax.set_title(target);ax.set_ylabel('Contribuição escalada ao ΔR²');ax.grid(axis='y',alpha=.2);ax.text(.02,.97,f'ΔR² = {s.r2:+.3f}\nIC95% [{s.ci95_low:+.3f}; {s.ci95_high:+.3f}]',transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
fig.suptitle('Figura 5 · Ganho pareado: real + sintético versus real',weight='bold');fig.supxlabel('24 parcelas · intervalos por bootstrap pareado dentro de bloco, sem retreinar modelos',fontsize=9)
save(fig,'figura5_ganho');pd.concat(rows).to_csv(OUT/'figura5_dados.csv',index=False)
figure6_input=Path(os.environ.get('ABC_FIGURE6_INPUT',ROOT/'artifacts/runs/2324_glcm_band_gan/results/figure6_data.csv'))
subprocess.run([sys.executable,str(ROOT/'scripts/figura6_ablação_mapas_auxiliares.py'),'--input',str(figure6_input),'--output',str(OUT/'figura6_mapas_auxiliares')],check=True)
env=os.environ.copy();env['FIGURES_OUT']=str(OUT);env['FIGURES_CHOICES']=str(RUN/'choices_multiscale.csv')
if CORRECTION:env['FIGURES_CORRECTION_NOTE']='Correção restrita ao CIrededge real da parcela 131 em R5; demais parcelas e sintéticos preservados.'
subprocess.run([sys.executable,str(ROOT/'scripts/figura7_importancia_atributos.py')],env=env,check=True)
(OUT/'proveniencia.json').write_text(json.dumps({'escolhas':str(RUN/'choices_multiscale.csv'),'predicoes':str(RUN/'oof_selected_multiscale.csv'),'mapas_auxiliares':str(figure6_input),'sementes':list(SEEDS),'teste_externo_regressao':'imagem R5 real','safra':SEASON,'correcao':json.loads((RUN/'protocol.json').read_text()) if CORRECTION else json.loads(os.environ.get('ABC_FIGURES_CIRE_POLICY','null')),'observacao':'Figura 6 é experimento separado de ablação dos mapas; seleção de mapas ocorre dentro dos folds.'},ensure_ascii=False,indent=2)+'\n')
print('Figuras geradas:',OUT)
