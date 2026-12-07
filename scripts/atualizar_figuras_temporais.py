"""Gera comparações históricas e estritas a partir das predições e métricas auditadas."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
out = root / 'artifacts/analysis/temporal_visual_comparison'
paths = {'Biomassa': root / 'artifacts/analysis/strict_gan_regression_e2000', 'Produtividade': root / 'artifacts/analysis/strict_gan_regression_productivity_e2000'}
hist = pd.read_csv(out / 'figura4_metricas.csv')
scenarios = ['augment_real', 'augment_synthetic', 'augment_hybrid']
labels = ['Real', 'Sintético', 'Real + sintético']
colors = ['#4c78a8', '#f2a541', '#168a72']
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
rows = []
for i, (target, path) in enumerate(paths.items()):
    strict = pd.read_csv(path / 'metrics_comparison.csv')
    for j, horizon in enumerate(['V13', 'R5']):
        ax = axes[i, j]
        old = hist[(hist.target == target) & (hist.horizon == horizon)].set_index('scenario')
        x = np.arange(3)
        oldvals = [old.loc[s, 'r2'] for s in scenarios]
        pos = x - .18 if horizon == 'R5' else x
        bars = ax.bar(pos, oldvals, width=.34 if horizon == 'R5' else .55, color=colors, alpha=.55, label='Histórico · 200 épocas')
        ax.bar_label(bars, fmt='%.3f', fontsize=8, padding=3)
        for s, v in zip(scenarios, oldvals): rows.append(dict(target=target,horizon=horizon,protocol='historico_200',scenario=s,r2=v))
        if horizon == 'R5':
            sel = strict[strict.arm == 'strict'].set_index('scenario')
            vals = [sel.loc[s, 'r2'] for s in scenarios]
            bars = ax.bar(x + .18, vals, width=.34, color=colors, label='Corrigido · 2.000 épocas')
            ax.bar_label(bars, fmt='%.3f', fontsize=8, padding=3)
            for s, v in zip(scenarios, vals): rows.append(dict(target=target,horizon=horizon,protocol='corrigido_2000',scenario=s,r2=v))
        ax.axhline(0,color='#333',lw=.8); ax.set_xticks(x,labels,fontsize=9); ax.set_title(f'{target} · {horizon}'); ax.set_ylabel('R² externo'); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
        if horizon == 'R5': ax.legend(fontsize=8,loc='lower left' if target == 'Produtividade' else 'upper left')
fig.suptitle('Desempenho preditivo por composição do treinamento',fontsize=15,weight='bold')
fig.text(.5,-.10,'Teste externo com imagem real do estádio-alvo · 24 parcelas · média das predições de 3 sementes\nProtocolos históricos e corrigidos diferem também em seleção e, em parte, nos canais.',ha='center',fontsize=9)
for ext in ['png','svg','pdf']: fig.savefig(out / f'figura4_cenarios_atualizada.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
pd.DataFrame(rows).to_csv(out / 'figura4_atualizada_dados.csv',index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout='constrained')
allpoints=[]
blockcolors=['#4c78a8','#f58518','#54a24b','#b279a2']
for ax,(target,path) in zip(axes,paths.items()):
    data=pd.read_csv(path/'oof_predictions_ensemble.csv')
    data=data[(data.arm=='strict') & data.scenario.isin(['augment_real','augment_hybrid'])]
    wide=data.pivot(index=['fid','outer_block','y'],columns='scenario',values='prediction').reset_index()
    n=len(wide); sst=((wide.y-wide.y.mean())**2).sum()
    wide['contribuicao']=n*((wide.y-wide.augment_real)**2-(wide.y-wide.augment_hybrid)**2)/sst
    wide['target']=target; allpoints.append(wide)
    rng=np.random.default_rng(2026)
    for b in range(1,5):
        v=wide[wide.outer_block==b].contribuicao
        ax.scatter(b+rng.uniform(-.13,.13,len(v)),v,color=blockcolors[b-1],s=32,alpha=.8,label=f'Bloco {b}')
    c=pd.read_csv(path/'contrasts.csv'); c=c[(c.arm=='strict') & (c.contrast=='hybrid_minus_real')].iloc[0]
    ax.errorbar(5,c.delta_r2,yerr=[[c.delta_r2-c.ci95_low],[c.ci95_high-c.delta_r2]],fmt='D',color='black',capsize=5,markersize=6)
    ax.axhline(0,color='#444',lw=.8); ax.set_xticks([1,2,3,4,5],['1','2','3','4','ΔR²\nIC95%']); ax.set_title(f'{target} · R5'); ax.set_xlabel('Bloco externo / contraste agregado'); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    ax.annotate(f'ΔR² = {c.delta_r2:+.3f}\nIC95% [{c.ci95_low:+.3f}; {c.ci95_high:+.3f}]',xy=(.03,.97),xycoords='axes fraction',va='top',fontsize=9,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
axes[0].set_ylabel('Contribuição escalada ao ΔR²')
fig.suptitle('Ganho pareado: real + sintético em relação ao real',fontsize=15,weight='bold')
fig.text(.5,-.10,'Protocolo corrigido · R5 · 24 parcelas · GAN de 2.000 épocas · teste externo com imagem real\nPontos: contribuições por parcela; losango: ΔR²; barras: IC95% pareado por bloco, sem retreino.',ha='center',fontsize=9)
for ext in ['png','svg','pdf']: fig.savefig(out/f'figura5_ganho_atualizada.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
pd.concat(allpoints,ignore_index=True).to_csv(out/'figura5_atualizada_contribuicoes.csv',index=False)
(out/'figuras_atualizadas_proveniencia.json').write_text(json.dumps({'historico':str(out/'figura4_metricas.csv'),'resultados_estritos':{k:str(v) for k,v in paths.items()},'seeds':[7,11,23],'teste_externo':'atributos da imagem real do estadio alvo','bootstrap':'10000 reamostragens pareadas por parcela dentro de bloco; sem retreino','script':str(Path(__file__).resolve())},indent=2,ensure_ascii=False)+'\n')
