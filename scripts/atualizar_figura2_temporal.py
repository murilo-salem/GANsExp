"""Reconstrói R5 com checkpoints externos do experimento estrito."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from milho_experiment.temporal import build_records, load_record
from milho_experiment.pipeline.stage_08_scenarios.stage12_temporal_gan_value import train_gan, generate

root=Path(__file__).resolve().parents[1]
stage=root/'artifacts/archive/legacy/pipeline/stage4_2324'
table=root/'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx'
features=root/'artifacts/runs/2324_strict_gan_regression_e2000/results/features'
out=root/'artifacts/analysis/temporal_visual_comparison'
records=build_records(stage,table,'R5')
fig,axes=plt.subplots(2,5,figsize=(14,6),layout='constrained')
rows=[]
for row,fid in enumerate([1,132]):
    r=next(r for r in records if r.fid==fid)
    train=[x for x in records if x.block!=r.block]
    blocks='-'.join(str(x) for x in sorted({x.block for x in train}))
    cp=features/f'blocks{blocks}_s7_e2000.pth'
    payload=torch.load(cp,map_location='cpu',weights_only=True)
    assert sorted(payload['train_fids'])==sorted(x.fid for x in train) and fid not in payload['train_fids']
    model=train_gan(train,(),epochs=2000,seed=7,batch_size=4,device=torch.device('cpu'),checkpoint=cp)
    fake=generate(model,[r],(),torch.device('cpu'))[fid]
    _,real=load_record(r)
    mask=np.any(real!=0,axis=-1)
    fake_show=fake.copy(); fake_show[~mask]=0
    values=np.concatenate([real[mask],fake[mask]],axis=0)
    limits=np.percentile(values,[2,98],axis=0)
    def fcc(a):
        return np.clip((a[..., [2,0,1]]-limits[0,[2,0,1]])/(limits[1,[2,0,1]]-limits[0,[2,0,1]]+1e-8),0,1)
    axes[row,0].imshow(fcc(real));axes[row,1].imshow(fcc(fake_show))
    error=np.abs(fake-real); error[~mask]=np.nan
    for b in range(3): im=axes[row,b+2].imshow(error[...,b],vmin=0,vmax=0.5,cmap='magma')
    for ax in axes[row]: ax.set_xticks([]);ax.set_yticks([])
    axes[row,0].set_ylabel(f'Parcela {fid} · bloco {r.block}\nN = {r.dose_n} kg ha⁻¹',fontsize=9)
    rows.append(dict(fid=fid,bloco=r.block,dose_n=r.dose_n,seed=7,epocas=2000,train_blocks=blocks,checkpoint=str(cp.relative_to(root)),checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),pixels_mask=int(mask.sum()),mae_red=float(np.mean(error[...,0][mask])),mae_rededge=float(np.mean(error[...,1][mask])),mae_nir=float(np.mean(error[...,2][mask]))))
for ax,title in zip(axes[0],['R5 real\nfalsa-cor','R5 sintético\nfalsa-cor','Erro absoluto\nRed','Erro absoluto\nRedEdge','Erro absoluto\nNIR']): ax.set_title(title)
fig.colorbar(im,ax=axes[:,2:].ravel().tolist(),shrink=.7,label='Erro absoluto (escala normalizada)')
fig.suptitle('Reconstrução de R5 e erro por banda · GAN temporal',fontsize=15,weight='bold')
fig.text(.5,-.04,'Exemplos de parcelas mantidas fora do treino da GAN · semente 7 · 2.000 épocas\nMáscara definida pelos pixels não nulos da imagem real; falsa-cor com escala comum em cada par.',ha='center',fontsize=9)
for ext in ['png','svg','pdf']:fig.savefig(out/f'figura2_reconstrucao_atualizada.{ext}',dpi=220,bbox_inches='tight')
pd.DataFrame(rows).to_csv(out/'figura2_atualizada_metricas.csv',index=False)
