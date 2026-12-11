"""Reproduce R5 figures 1–7 for three targets using completed artifacts only.

No GAN training, selection search or source-cache mutations. Missing map arms
are explicitly labelled, never filled from another experiment.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from milho_experiment.temporal import build_season_records, crop_records, load_record
from milho_experiment.pipeline.stage_08_scenarios import stage12_temporal_gan_value as temporal

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT/'artifacts/analysis/temporal_visual_comparison/com_clorofila'
TARGETS = ('Biomassa', 'Produtividade', 'CHL_total')
LABELS = {'Biomassa': 'Biomass', 'Produtividade': 'Grain yield', 'CHL_total': 'Total chlorophyll'}
SCENARIOS = ('augment_real', 'augment_synthetic', 'augment_hybrid')
SC_LABELS = ('Real', 'Synthetic', 'Real + synthetic')
COLORS = ('#4c78a8', '#e7a33e', '#168a72')
SEEDS = (7, 11, 23)
NAMES = sorted(temporal.parcel_features(np.ones((16, 16, 3), np.float32)))
ATTRS = ('NDVI', 'NDRE', 'SAVI', 'CIrededge', 'glcm_correlation', 'glcm_homogeneity')
CATEGORY_LABELS = {'Textura GLCM': 'GLCM texture', 'Índice de vegetação': 'Vegetation index',
                   'Resumo espectral': 'Spectral summary', 'Estrutura vegetal': 'Vegetation structure'}
TITLES = ('temporal', 'reconstrucao', 'atributos', 'cenarios', 'ganho', 'mapas_auxiliares', 'importancia_atributos')


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Package:
    def __init__(self, season, output, device):
        self.season, self.out, self.device = season, output/season, torch.device(device)
        self.out.mkdir(parents=True, exist_ok=True)
        self.files, self.checkpoints, self.cache, self.map_missing = set(), [], {}, []
        self.figure_texts = {}
        table = ROOT/f'data/raw/safra_20{season[:2]}_20{season[2:]}/field/parametros_{season}_normalizado.xlsx'
        stage = ROOT/('artifacts/archive/legacy/pipeline/stage4_2324' if season == '2324' else 'artifacts/runs/2223_stage4_phenology/results')
        records = build_season_records(stage, table, season=season)
        chl = ROOT/'artifacts/runs/chlorophyll_r5_fresh'/season
        assert (chl/'completion.json').is_file(), 'Clorofila ainda não concluída'
        self.files.update([table, chl/'completion.json', chl/'protocol.json'])
        bp = ROOT/('artifacts/runs/2324_parcel131_only' if season == '2324' else 'artifacts/runs/2223_r5_replication/pix2pix_ablation')
        self.sources = {t: chl/'pix2pix_ablation' if t == 'CHL_total' else bp for t in TARGETS}
        self.records = {t: [replace(r, target_feature_policy='valid_real_r5_cire') if season == '2324' and t == 'CHL_total' else r
                            for r in records if np.isfinite(r.target(t))] for t in TARGETS}
        self.choices, summaries, predictions = {}, [], []
        for t, source in self.sources.items():
            paths = [source/n for n in ('choices_multiscale.csv', 'summary_multiscale.csv', 'oof_selected_multiscale.csv')]
            self.files.update(paths)
            self.choices[t] = pd.read_csv(paths[0]).query('target == @t')
            summaries.append(pd.read_csv(paths[1]).query('target == @t'))
            frame = pd.read_csv(paths[2]).query('target == @t')
            self.validate_predictions(t, frame)
            predictions.append(frame)
        self.summary, self.predictions = pd.concat(summaries), pd.concat(predictions)
        self.ensemble = self.predictions.groupby(['target','scenario','fid','outer_block','y'], as_index=False).prediction.mean()
        for (t, scenario), frame in self.ensemble.groupby(['target','scenario']):
            saved = self.summary.query('target == @t and scenario == @scenario').iloc[0]
            actual = [r2_score(frame.y,frame.prediction), mean_squared_error(frame.y,frame.prediction)**.5, mean_absolute_error(frame.y,frame.prediction)]
            np.testing.assert_allclose(actual, saved[['r2','rmse','mae']].astype(float), rtol=1e-9, atol=1e-8)
        self.note = ('2023/24 · Real CIrededge: biomass/yield, plot 131; chlorophyll, plots 130 and 131.' if season == '2324'
                     else '2022/23 · Real R5 CIrededge corrected in crops 2, 12 and 13 · two image crops per block × N-rate unit.')
        self.note += '\nExploratory reanalysis · original correction policies retained · synthetic images unchanged.'
        self.summary.to_csv(self.out/'resumo_resultados.csv', index=False)
        self.ensemble.to_csv(self.out/'predicoes_ensemble.csv', index=False)

    def validate_predictions(self, target, frame):
        records = self.records[target]
        assert len(records) == (23 if self.season == '2223' and target == 'CHL_total' else 24)
        assert not frame.duplicated(['scenario','seed','fid']).any()
        assert set(frame.scenario) == set(SCENARIOS) and set(frame.seed) == set(SEEDS)
        assert np.isfinite(frame[['y','prediction']]).all().all()
        for (_, _), group in frame.groupby(['scenario','seed']):
            assert set(group.fid) == {r.fid for r in records}
            by_id = group.set_index('fid')
            for r in records:
                assert int(by_id.loc[r.fid,'outer_block']) == r.block
                np.testing.assert_allclose(by_id.loc[r.fid,'y'], r.target(target))

    def selected(self, target, outer):
        row = self.choices[target].set_index('outer_block').loc[outer]
        return ROOT/row.source, row.chosen_variant

    def vector(self, run, records, blocks, seed, fid, kind):
        prefix = run/'features'/f"blocks{'-'.join(map(str,sorted(blocks)))}_s{seed}_e2000"
        if prefix not in self.cache:
            path = prefix.with_suffix('.json'); meta = read_json(path)
            expected = sorted(r.fid for r in records if r.block in blocks)
            assert meta['train_fids'] == expected, (prefix, expected)
            assert meta['train_blocks'] == sorted(blocks)
            assert meta['seed'] == seed and meta['epochs'] == 2000
            self.files.add(path)
            # NPZ hashes are recorded once in the final provenance manifest.
            path = prefix.with_suffix('.npz'); self.files.add(path)
            with np.load(path, allow_pickle=False) as z:
                self.cache[prefix] = (meta, {key: z[key].copy() for key in z.files})
        meta, arrays = self.cache[prefix]
        assert fid not in meta['train_fids']
        record = next(r for r in records if r.fid == fid)
        assert record.block not in blocks
        return arrays[f'{fid}_{kind}'].copy()

    def save(self, fig, number):
        fig.suptitle(f"Figure {number} · {['Phenological history and R5 generation','R5 spectral reconstruction','Real–synthetic feature agreement','Predictive performance','Paired gain: hybrid − real','Auxiliary-map ablation','Feature importance'][number-1]} · {'2023/24' if self.season == '2324' else '2022/23'}", weight='bold', fontsize=14)
        fig.text(.5, -.015, self.note, ha='center', va='top', fontsize=8)
        for ext in ('png','pdf','svg'):
            (self.out/ext.upper()).mkdir(exist_ok=True)
            fig.savefig(self.out/ext.upper()/f'figura{number}_{TITLES[number-1]}.{ext}', dpi=180, bbox_inches='tight')
        from matplotlib.text import Text
        self.figure_texts[str(number)] = [item.get_text() for item in fig.findobj(Text) if item.get_text()]
        plt.close(fig)
        print(self.season, 'figura', number, 'concluída', flush=True)

    def visuals(self):
        samples = []
        for t in TARGETS:
            records = self.records[t]
            examples = ([next(r for r in records if r.fid == fid) for fid in (1,132)] if self.season == '2324'
                        else [next(r for r in records if r.block == b) for b in (1,4)])
            for r in examples:
                run, variant = self.selected(t,r.block)
                train = [q for q in records if q.block != r.block]
                blocks = sorted({q.block for q in train})
                checkpoint = run/'features'/f"blocks{'-'.join(map(str,blocks))}_s7_e2000.pth"
                if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
                payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
                assert payload['train_fids'] == sorted(q.fid for q in crop_records(train))
                assert payload['epochs'] == 2000 and payload['seed'] == 7
                assert payload['aux_names'] == []
                assert not {q.fid for q in crop_records([r])} & set(payload['train_fids'])
                # Explicit loading only: this path cannot fall back to training.
                model = temporal._new_generator(payload['input_nc'],self.device)
                model.load_state_dict(payload['state_dict']); model.eval()
                fake = temporal.generate(model,[r],(),self.device)[r.fid]
                del model, payload
                history, real = load_record(r)
                mask = np.any(real != 0,axis=-1)
                fake = fake.copy();fake[~mask] = 0
                samples.append((t,r,history,real,fake,mask,variant))
                self.checkpoints.append(dict(target=t,fid=r.fid,outer_block=r.block,variant=variant,checkpoint=str(checkpoint),sha256=digest(checkpoint),representative_crop=r.fid))
        def rgb(a,lo,hi):return np.clip((a[..., [2,0,1]]-lo)/(hi-lo+1e-8),0,1)
        fig, axes = plt.subplots(6,6,figsize=(17,16),layout='constrained')
        for i,(t,r,h,real,fake,mask,variant) in enumerate(samples):
            stack = np.concatenate([x[mask][:,[2,0,1]] for x in (*h,real)])
            lo,hi = np.percentile(stack,[2,98],axis=0)
            for j,img in enumerate([*h,real,fake]):
                axes[i,j].imshow(rgb(img,lo,hi));axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
            axes[i,0].set_ylabel(f'{LABELS[t]}\nPlot {r.fid} · block {r.block}',fontsize=9)
            axes[i,-1].text(.02,.03,variant,transform=axes[i,-1].transAxes,color='white',fontsize=8,bbox=dict(facecolor='black',alpha=.7))
        for ax,title in zip(axes[0],[f'{s} real' for s in samples[0][1].history_stages]+['R5 real','R5 synthetic']):ax.set_title(title)
        fig.supxlabel('Seed 7 · false color: NIR/Red/RedEdge · common scale per example · held-out block excluded from GAN training\n2022/23: representative image crop; agronomic metrics aggregate both crops.',fontsize=9)
        self.save(fig,1)
        fig, axes = plt.subplots(6,5,figsize=(16,17),layout='constrained'); rows=[]
        for i,(t,r,h,real,fake,mask,variant) in enumerate(samples):
            stack=np.concatenate([real[mask][:,[2,0,1]],fake[mask][:,[2,0,1]]]);lo,hi=np.percentile(stack,[2,98],axis=0)
            axes[i,0].imshow(rgb(real,lo,hi));axes[i,1].imshow(rgb(fake,lo,hi))
            error=np.abs(real-fake);error[~mask]=np.nan
            for b in range(3):im=axes[i,b+2].imshow(error[...,b],vmin=0,vmax=.5,cmap='magma')
            for ax in axes[i]:ax.set_xticks([]);ax.set_yticks([])
            axes[i,0].set_ylabel(f'{LABELS[t]}\nPlot {r.fid} · {variant}',fontsize=9)
            rows.append(dict(target=t,fid=r.fid,block=r.block,variant=variant,**{f'mae_{b}':float(np.nanmean(error[...,j])) for j,b in enumerate(['red','rededge','nir'])}))
        for ax,title in zip(axes[0],['R5 real','R5 synthetic','Red error','RedEdge error','NIR error']):ax.set_title(title)
        fig.colorbar(im,ax=axes[:,2:].ravel().tolist(),shrink=.5,label='Absolute error (normalized)')
        self.save(fig,2);pd.DataFrame(rows).to_csv(self.out/'figura2_dados.csv',index=False)

    def attributes(self):
        rows=[]
        for t in TARGETS:
            records=self.records[t]
            for r in records:
                run,variant=self.selected(t,r.block);blocks=sorted({q.block for q in records if q.block!=r.block})
                for seed in SEEDS:
                    real=self.vector(run,records,blocks,seed,r.fid,'T');fake=self.vector(run,records,blocks,seed,r.fid,'S')
                    for attr in ATTRS:
                        j=NAMES.index(attr);rows.append(dict(target=t,fid=r.fid,block=r.block,seed=seed,variant=variant,attribute=attr,real=real[j],synthetic=fake[j]))
        raw=pd.DataFrame(rows);raw.to_csv(self.out/'figura3_dados_sementes.csv',index=False)
        pairs=raw.groupby(['target','fid','block','attribute'],as_index=False)[['real','synthetic']].mean()
        pairs.to_csv(self.out/'figura3_dados.csv',index=False)
        fig,axes=plt.subplots(3,6,figsize=(22,11),layout='constrained');metrics=[]
        for i,t in enumerate(TARGETS):
            for j,attr in enumerate(ATTRS):
                ax=axes[i,j];d=pairs.query('target == @t and attribute == @attr')
                assert len(d)==len(self.records[t])
                for b in range(1,5):
                    q=d[d.block==b];ax.scatter(q.real,q.synthetic,s=16,label=f'Block {b}',alpha=.8)
                lo=min(d.real.min(),d.synthetic.min());hi=max(d.real.max(),d.synthetic.max());pad=max((hi-lo)*.06,1e-5)
                ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'--',color='gray');ax.set_xlim(lo-pad,hi+pad);ax.set_ylim(lo-pad,hi+pad)
                if attr=='CIrededge':ax.set_xscale('symlog',linthresh=1);ax.set_yscale('symlog',linthresh=1)
                r=float(np.corrcoef(d.real,d.synthetic)[0,1]);mae=float(abs(d.real-d.synthetic).mean())
                ax.set_title(f'{LABELS[t]} · {attr}',fontsize=9);ax.set_xlabel('Real');ax.set_ylabel('Synthetic')
                ax.text(.03,.97,f'r={r:.2f}\nMAE={mae:.3f}\nn={len(d)}',transform=ax.transAxes,va='top',fontsize=8,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
                metrics.append(dict(target=t,attribute=attr,n=len(d),pearson_r=r,mae=mae))
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.09),ncol=4,frameon=False)
        fig.supxlabel('Mean across three seeds · variants selected separately for each target · CIrededge: symlog axes; metrics on original scale',fontsize=9)
        self.save(fig,3);pd.DataFrame(metrics).to_csv(self.out/'figura3_metricas.csv',index=False)

    def performance(self):
        fig,axes=plt.subplots(3,3,figsize=(14,11),layout='constrained')
        for i,t in enumerate(TARGETS):
            data=self.summary[self.summary.target==t].set_index('scenario')
            for j,metric in enumerate(['r2','rmse','mae']):
                ax=axes[i,j];values=[data.loc[s,metric] for s in SCENARIOS]
                bars=ax.bar(['Real','Synthetic','Real +\nsynthetic'],values,color=COLORS)
                ax.bar_label(bars,fmt='%.3f' if metric=='r2' else '%.2f',padding=3,fontsize=9)
                ax.margins(y=.18);ax.axhline(0,color='gray',lw=.7);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
                ax.set_title(f'{LABELS[t]} · {metric.upper() if metric != "r2" else "R²"} · n={len(self.records[t])}')
        fig.supxlabel('Held-out test uses real R5 in every scenario · metrics of mean predictions across three seeds\nRMSE/MAE use each target’s original units; bar heights are not comparable across targets.',fontsize=9)
        self.save(fig,4);self.summary.to_csv(self.out/'figura4_dados.csv',index=False)
        fig,axes=plt.subplots(1,3,figsize=(15,5.5),layout='constrained');rows=[]
        for ax,t in zip(axes,TARGETS):
            data=self.ensemble[self.ensemble.target==t]
            d=data.pivot(index=['fid','outer_block','y'],columns='scenario',values='prediction').reset_index()
            n=len(d);sst=((d.y-d.y.mean())**2).sum()
            d['contribuicao']=n*((d.y-d.augment_real)**2-(d.y-d.augment_hybrid)**2)/sst;d['target']=t;rows.append(d)
            s=self.summary.query('target == @t and scenario == "hybrid_minus_real"').iloc[0]
            np.testing.assert_allclose(d.contribuicao.mean(),s.r2,atol=1e-12)
            from milho_experiment.temporal import paired_stratified_bootstrap_delta
            lo,hi=paired_stratified_bootstrap_delta(d.y,d.augment_real,d.augment_hybrid,d.outer_block)
            np.testing.assert_allclose([lo,hi],[s.ci95_low,s.ci95_high],atol=1e-9)
            rng=np.random.default_rng(2026)
            for b in range(1,5):
                q=d[d.outer_block==b];ax.scatter(b+rng.uniform(-.12,.12,len(q)),q.contribuicao,s=25)
            ax.errorbar(5,s.r2,yerr=[[s.r2-s.ci95_low],[s.ci95_high-s.r2]],fmt='D',color='black',capsize=5)
            ax.axhline(0,color='gray');ax.set_xticks([1,2,3,4,5],['1','2','3','4','ΔR²\n95% CI'])
            ax.set_title(f'{LABELS[t]} · n={n}');ax.set_ylabel('Scaled contribution to ΔR²')
            ax.text(.02,.97,f'ΔR²={s.r2:+.3f}\n95% CI [{s.ci95_low:+.3f}; {s.ci95_high:+.3f}]',transform=ax.transAxes,va='top',fontsize=9)
        fig.supxlabel('Paired bootstrap of field units within blocks · 10,000 resamples, without refitting\nIndividual contributions are not plot-level R²; a CI including zero does not establish a gain.',fontsize=9)
        self.save(fig,5);pd.concat(rows).to_csv(self.out/'figura5_dados.csv',index=False)

    def maps(self):
        bp=ROOT/('artifacts/runs/2324_parcel131_only/glcm_band_gan' if self.season=='2324' else 'artifacts/runs/2223_r5_replication/glcm_gan')
        chl=ROOT/'artifacts/runs/chlorophyll_r5_fresh'/self.season/'glcm_gan'
        frames=[]
        for t in TARGETS:
            path=(chl if t=='CHL_total' else bp)/'summary.csv'
            if not path.exists():self.map_missing.append(t);continue
            self.files.add(path);frame=pd.read_csv(path).query('target == @t');assert set(frame.arm)=={'sem_mapas','com_mapas'}
            assert set(frame.n_plots)=={len(self.records[t])};frames.append(frame)
        data=pd.concat(frames);data.to_csv(self.out/'figura6_dados.csv',index=False)
        fig,axes=plt.subplots(3,2,figsize=(11,11),layout='constrained')
        for i,t in enumerate(TARGETS):
            for j,metric in enumerate(['r2','ssim']):
                ax=axes[i,j];ax.set_title(f'{LABELS[t]} · {"R²" if metric=="r2" else "SSIM"}')
                if t in self.map_missing:
                    ax.text(.5,.5,'RESULT UNAVAILABLE\nMap ablation not completed',ha='center',va='center',transform=ax.transAxes,color='#64748b');ax.set_xticks([]);ax.set_yticks([]);continue
                q=data[data.target==t].set_index('arm');bars=ax.bar(['Without maps','With maps'],[q.loc[a,metric] for a in ['sem_mapas','com_mapas']],color=['#64748b','#0f766e'])
                ax.bar_label(bars,fmt='%.3f',padding=3);ax.margins(y=.18);ax.set_ylabel(metric.upper());ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
                ax.set_xlabel(f'n={len(self.records[t])}')
        fig.supxlabel('Separate experiment: fixed ExtraTrees, hybrid training and real test data · no CI for the difference\nSSIM evaluates images; R² evaluates agronomic prediction.',fontsize=9)
        self.save(fig,6)

    def importance(self):
        rows=[];checks=[]
        for t in TARGETS:
            records=self.records[t]
            for seed in SEEDS:
                for outer in range(1,5):
                    run,variant=self.selected(t,outer)
                    train=[r for r in records if r.block!=outer];test=[r for r in records if r.block==outer]
                    blocks=sorted({r.block for r in train})
                    real=np.stack([self.vector(run,records,[b for b in blocks if b!=r.block],seed,r.fid,'T') for r in train])
                    fake=np.stack([self.vector(run,records,[b for b in blocks if b!=r.block],seed,r.fid,'S') for r in train])
                    x=np.concatenate([real,fake]);y=np.tile([r.target(t) for r in train],2)
                    xt=np.stack([self.vector(run,records,blocks,seed,r.fid,'T') for r in test]);yt=np.array([r.target(t) for r in test])
                    path=run/f'selection_strict_augment_hybrid_o{outer}_s{seed}.json';self.files.add(path);d=read_json(path)
                    model=next(est for name,est,_ in temporal._model_searches(seed+outer,x.shape[1],len(x)) if name==d['model'])
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore');model=clone(model).set_params(**d['params']).fit(x,y)
                    baseline=np.asarray(model.predict(xt)).ravel()
                    saved=self.predictions.query('target == @t and scenario == "augment_hybrid" and seed == @seed and outer_block == @outer').set_index('fid').loc[[r.fid for r in test],'prediction'].to_numpy()
                    np.testing.assert_allclose(baseline,saved,rtol=1e-5,atol=1e-3)
                    checks.append(dict(target=t,seed=seed,outer_block=outer,model=d['model'],variant=variant,n_test=len(test),max_prediction_difference=float(abs(baseline-saved).max())))
                    mse=np.mean((yt-baseline)**2);support=model.named_steps['select'].get_support()
                    for j,name in enumerate(NAMES):
                        effects=[]
                        for repeat in range(10 if support[j] else 0):
                            rng=np.random.default_rng(7000+seed*100+outer*1000+j*31+repeat)
                            shuffled=xt.copy();shuffled[:,j]=shuffled[rng.permutation(len(test)),j]
                            effects.append(float(np.mean((yt-model.predict(shuffled).ravel())**2)-mse))
                        category=('Textura GLCM' if name.startswith('glcm') else 'Índice de vegetação' if name in {'NDVI','NDRE','SAVI','CIrededge'} else 'Resumo espectral' if name.startswith('spec_') else 'Estrutura vegetal')
                        rows.append(dict(target=t,attribute=name,category=category,seed=seed,outer_block=outer,selected=int(support[j]),delta_mse=float(np.mean(effects)) if effects else 0.))
        details=pd.DataFrame(rows);details.to_csv(self.out/'figura7_mda_por_fold.csv',index=False)
        pd.DataFrame(checks).to_csv(self.out/'figura7_reconstrucao_modelos.csv',index=False)
        summary=details.groupby(['target','attribute','category'],as_index=False).agg(delta_mse=('delta_mse','mean'),selection_frequency=('selected','mean'))
        for t in TARGETS:
            y=np.array([r.target(t) for r in self.records[t]])
            summary.loc[summary.target==t,'delta_r2']=summary.loc[summary.target==t,'delta_mse']/np.var(y)
        summary.to_csv(self.out/'figura7_importancia_mda.csv',index=False)
        fig,axes=plt.subplots(1,3,figsize=(19,8),layout='constrained')
        palette={'Textura GLCM':'#8b5cf6','Índice de vegetação':'#0f766e','Resumo espectral':'#2563eb','Estrutura vegetal':'#a16207'}
        for ax,t in zip(axes,TARGETS):
            part=summary[summary.target==t].nlargest(12,'delta_r2').sort_values('delta_r2')
            ax.barh(part.attribute,part.delta_r2,color=[palette[c] for c in part.category]);ax.axvline(0,color='gray',lw=.8)
            ax.set_title(f'{LABELS[t]} · n={len(self.records[t])}');ax.set_xlabel('Mean normalized performance decrease (ΔMSE / Var(Y))');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=color,label=CATEGORY_LABELS[label]) for label,color in palette.items()],loc='lower center',bbox_to_anchor=(.5,-.10),ncol=4,frameon=False)
        fig.supxlabel('Hybrid training, real test data · 4 blocks × 3 seeds · 10 permutations per selected feature\nDescriptive importance, not causal effects; correlated features share predictive signal.',fontsize=9)
        self.save(fig,7)

    def finish(self):
        outputs=[self.out/ext.upper()/f'figura{i}_{title}.{ext}' for i,title in enumerate(TITLES,1) for ext in ('png','pdf','svg')]
        assert all(p.is_file() for p in outputs)
        manifest=dict(season=self.season,targets=list(TARGETS),n_units={t:len(r) for t,r in self.records.items()},seeds=list(SEEDS),epochs=2000,
                      external_test='Real R5 in all regression scenarios',correction_note=self.note,gan_training=False,
                      figure_language='en',figure_texts=self.figure_texts,
                      missing_map_targets=self.map_missing,checkpoints=self.checkpoints,
                      inputs={str(p.relative_to(ROOT)):digest(p) for p in sorted(self.files)},
                      outputs={str(p.relative_to(self.out)):digest(p) for p in outputs},completed_utc=datetime.now(timezone.utc).isoformat())
        (self.out/'proveniencia.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        text=f'# Figuras GANs com clorofila · {self.season}\n\nFiguras 1–7 nas subpastas PNG/, PDF/ e SVG/. Somente inferência de checkpoints existentes e reconstrução dos regressores salvos; sem novos treinos ou buscas.\n\n{self.note}\n\n'
        text+='Clorofila: resultados finais de chlorophyll_r5_fresh. Biomassa/produtividade: pacote consolidado de cada safra. As métricas dos três cenários e o bootstrap foram conferidos contra os arquivos originais.\n\n'
        if self.map_missing:text+='Figura 6: faltam resultados de mapas para '+', '.join(self.map_missing)+'. Os painéis são explicitamente identificados como indisponíveis.\n\n'
        text+='Figura 7: todas as predições reconstruídas foram verificadas antes da permutação. ΔMSE é normalizado pela variância do alvo no conjunto da safra; não é uma média de quedas de R² calculadas por fold.\n'
        (self.out/'LEIA_ME.md').write_text(text)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seasons',nargs='+',choices=['2324','2223'],default=['2324','2223'])
    ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--device',default='cpu')
    ap.add_argument('--figures',nargs='+',type=int,choices=range(1,8),default=list(range(1,8)),help='Regenerar somente estas figuras em um pacote existente; 1 e 2 são geradas juntas.')
    args=ap.parse_args();torch.set_num_threads(4);torch.backends.cudnn.enabled=False
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for season in args.seasons:
        package=Package(season,args.out,args.device)
        if {1,2} & set(args.figures): package.visuals()
        if 3 in args.figures: package.attributes()
        if {4,5} & set(args.figures): package.performance()
        if 6 in args.figures: package.maps()
        elif (package.out/'proveniencia.json').exists():
            package.map_missing=read_json(package.out/'proveniencia.json')['missing_map_targets']
        if 7 in args.figures: package.importance()
        if (package.out/'proveniencia.json').exists():
            previous=read_json(package.out/'proveniencia.json')
            package.figure_texts={**previous.get('figure_texts',{}),**package.figure_texts}
            if not package.checkpoints: package.checkpoints=previous['checkpoints']
            package.files.update(ROOT/p for p in previous['inputs'])
        package.finish()
    print('Pacote concluído:',args.out,flush=True)


if __name__=='__main__': main()
