"""Reconstruct completed Pix2Pix regressors and inspect their held-out attributes.

Reads only completed caches. Does not train a GAN or modify the ongoing run.
"""
from pathlib import Path
import argparse
import json
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from milho_experiment.season_2223 import ROOT, DEFAULT_OUT, records
from milho_experiment.temporal import crop_records, assert_disjoint
from milho_experiment.pipeline.stage_08_scenarios import strict_gan_regression as strict

LABELS={'augment_real':'Real', 'augment_synthetic':'Sintético', 'augment_hybrid':'Real + sintético'}
COLORS={'Textura GLCM':'#8b5cf6','Índice de vegetação':'#0f766e',
        'Resumo espectral R/RE/NIR':'#2563eb','Estrutura vegetal':'#a16207'}


def category(name):
    if name.startswith('glcm'):return 'Textura GLCM'
    if name in ('NDVI','NDRE','SAVI','CIrededge','EVI2'):return 'Índice de vegetação'
    if name.startswith('spec_'):return 'Resumo espectral R/RE/NIR'
    return 'Estrutura vegetal'


class Cache:
    def __init__(self, root, seed):
        self.root,self.seed,self.memory=root,seed,{}

    def evaluation(self, train, test):
        assert_disjoint(train,test)
        blocks=sorted({r.block for r in train})
        key='blocks'+'-'.join(map(str,blocks))+f'_s{self.seed}_e2000'
        path=self.root/key
        metadata=json.loads(path.with_suffix('.json').read_text())
        assert metadata['train_fids']==sorted(r.fid for r in train)
        assert metadata['crop_train_fids']==sorted(r.fid for r in crop_records(train))
        assert metadata['target_feature_policy']=='2223_real_r5_cire'
        assert not set(metadata['train_blocks']).intersection(r.block for r in test)
        if key not in self.memory:
            with np.load(path.with_suffix('.npz')) as data:
                self.memory[key]={int(fid):{k:data[f'{fid}_{k}'].copy() for k in ('H','T','S')}
                                  for fid in data['fids']}
        return {r.fid:self.memory[key][r.fid] for r in test}

    def crossfit(self, train):
        result={}
        for held in sorted({r.block for r in train}):
            result.update(self.evaluation([r for r in train if r.block!=held],
                                          [r for r in train if r.block==held]))
        return result


def plot(summary, scenario, out):
    fig,axes=plt.subplots(1,2,figsize=(12,7),layout='constrained')
    for ax,target in zip(axes,('Biomassa','Produtividade')):
        part=summary[(summary.target==target)&(summary.scenario==scenario)&(summary.selection_count>0)]
        part=part.nlargest(12,'delta_r2').sort_values('delta_r2')
        ax.barh(part.attribute,part.delta_r2,color=[COLORS[k] for k in part.category])
        ax.axvline(0,color='#334155',lw=.8)
        ax.set_title(target)
        ax.set_xlabel('Queda média de R² ao permutar o atributo')
        ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
    fig.suptitle(f'Importância dos atributos · Pix2Pix padrão · treino {LABELS[scenario]}',weight='bold')
    fig.text(.5,-.08,'Safra 2022/23 · R5 · teste externo real · 24 unidades bloco+dose · 4 blocos × 3 sementes\n'
        '10 permutações por atributo e fold; importância descritiva. CIrededge real corrigido em 13 pixels auditados.',
        ha='center',fontsize=9)
    name=('figura7_importancia_atributos' if scenario=='augment_hybrid' else f'figura7_importancia_{scenario}')
    for ext in ('png','pdf','svg'):fig.savefig(out/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,default=DEFAULT_OUT)
    ap.add_argument('--out',type=Path,default=ROOT/'artifacts/analysis/temporal_visual_comparison/2223_r5_replication/baseline_pix2pix')
    args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    recs=records()
    names=sorted(strict.original.parcel_features(np.ones((16,16,3),np.float32)))
    rows=[];checks=[]
    for target in ('Biomassa','Produtividade'):
        run=args.run/'baseline'/target.lower()
        if not (run/'completion.json').is_file():raise RuntimeError(f'Run not complete: {run}')
        observed=pd.read_csv(run/'oof_predictions.csv')
        variance=float(np.var([r.target(target) for r in recs]))
        for seed in (7,11,23):
            cache=Cache(run/'features',seed)
            for outer in range(1,5):
                train=[r for r in recs if r.block!=outer];test=[r for r in recs if r.block==outer]
                train_bundle=cache.crossfit(train);test_bundle=cache.evaluation(train,test)
                for scenario in LABELS:
                    x,y,_,xt=strict.original.scenario_matrices(scenario,train,test,train_bundle,test_bundle,target,False)
                    yt=np.array([r.target(target) for r in test])
                    details=json.loads((run/f'selection_strict_{scenario}_o{outer}_s{seed}.json').read_text())
                    models={n:m for n,m,_ in strict.original._model_searches(seed+outer,x.shape[1],len(x))}
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        model=clone(models[details['model']]).set_params(**details['params']).fit(x,y)
                    baseline=np.asarray(model.predict(xt)).ravel()
                    expected=observed[(observed.arm=='strict')&(observed.scenario==scenario)&
                                      (observed.seed==seed)&(observed.outer_block==outer)]
                    expected=expected.set_index('fid').loc[[r.fid for r in test],'prediction'].to_numpy()
                    np.testing.assert_allclose(baseline,expected,rtol=1e-5,atol=1e-3)
                    checks.append(dict(target=target,scenario=scenario,seed=seed,outer_block=outer,
                                       max_prediction_difference=float(np.max(np.abs(baseline-expected)))))
                    selected=model.named_steps['select'].get_support()
                    base_mse=float(np.mean((yt-baseline)**2))
                    for j,name in enumerate(names):
                        effects=[]
                        for repeat in range(10 if selected[j] else 0):
                            rng=np.random.default_rng(7000+seed*100+outer*1000+j*31+repeat)
                            permuted=xt.copy();permuted[:,j]=permuted[rng.permutation(len(test)),j]
                            pred=np.asarray(model.predict(permuted)).ravel()
                            effects.append(float(np.mean((yt-pred)**2)-base_mse))
                        effect=float(np.mean(effects)) if effects else 0.
                        rows.append(dict(target=target,scenario=scenario,seed=seed,outer_block=outer,
                            model=details['model'],attribute=name,category=category(name),selected=int(selected[j]),
                            delta_mse=effect,delta_r2=effect/variance))
                print('RECONSTRUCTED',target,seed,outer,flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(out/'selected_attributes_and_importance_by_fold.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'model_reconstruction_checks.csv',index=False)
    summary=frame.groupby(['target','scenario','attribute','category'],as_index=False).agg(
        selection_count=('selected','sum'),selection_frequency=('selected','mean'),
        delta_mse=('delta_mse','mean'),delta_r2=('delta_r2','mean'))
    summary['n_models']=12
    summary.to_csv(out/'attribute_importance_summary.csv',index=False)
    for scenario in LABELS:plot(summary,scenario,out)
    lines=['# Atributos dos regressores — Pix2Pix padrão, safra 22/23','',
        'Modelos concluídos de 2.000 épocas e três sementes. '
        'Seleção reconstruída dos caches e hiperparâmetros registrados, sem novo treino de GAN. '
        'As 72 reconstruções precisam reproduzir as predições externas.',
        'Frequência de seleção: presença entre os atributos retidos em 12 modelos por alvo/cenário. '
        'Importância: aumento de MSE externo por permutação, normalizado pela variância global do alvo. '
        'Os atributos correlacionados compartilham informação; esta análise é descritiva e não mede causalidade.',
        'GLCMs são calculadas sobre NIR; o prefixo glcmw7 identifica descritores de janela local 7×7.']
    for scenario in LABELS:
        lines+=['',f'## Treinamento {LABELS[scenario]}','',
                '| Alvo | Atributo | Selecionado | Queda média de R² |','|---|---|---:|---:|']
        for target in ('Biomassa','Produtividade'):
            part=summary[(summary.target==target)&(summary.scenario==scenario)&(summary.selection_count>0)]
            for r in part.nlargest(8,'delta_r2').itertuples():
                lines.append(f'| {target} | {r.attribute} | {r.selection_count}/12 | {r.delta_r2:.4f} |')
    (out/'RELATORIO.md').write_text('\n'.join(lines)+'\n')
    (out/'completion.json').write_text(json.dumps({'complete':True,'variant':'baseline_pix2pix',
        'scenarios':list(LABELS),'n_models_reconstructed':len(checks),
        'max_prediction_difference':max(c['max_prediction_difference'] for c in checks)},indent=2)+'\n')
    print('OUTPUT',out,flush=True)


if __name__=='__main__':main()
