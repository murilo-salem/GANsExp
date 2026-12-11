"""Final R5 notebook controller: audit, cached recalculation, or isolated retraining.

Importing this module never trains a model. Historical results are read only;
new training runs live under a separate reproduction workspace.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .runtime import project_root

TARGETS = ('Biomassa', 'Produtividade', 'CHL_total')
SCENARIOS = ('augment_real', 'augment_synthetic', 'augment_hybrid')
GROUPS = ('main', 'variants', 'maps', 'architectures', 'figures', 'export')
PREPARED = ('artifacts/archive/legacy/pipeline/stage4_2324',
            'artifacts/runs/2223_stage4_phenology/results',
            'artifacts/runs/2324_5band_features/results',
            'artifacts/archive/legacy/pipeline/band5_2223')
ARCHITECTURES = {'modern': '2324_modern_gan_ablation_6h', 'generators': '2324_generator_ablation_e2000'}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')
    temp.replace(path)


def source_directory(root: Path, season: str, target: str) -> Path:
    if target == 'CHL_total':
        return root/'artifacts/runs/chlorophyll_r5_fresh'/season/'pix2pix_ablation'
    return root/('artifacts/runs/2324_parcel131_only' if season == '2324'
                 else 'artifacts/runs/2223_r5_replication/pix2pix_ablation')


@dataclass(frozen=True)
class Settings:
    mode: str = 'consult'
    run_id: str = 'pipeline_final_v1'
    seasons: tuple[str, ...] = ('2324', '2223')
    input_policy: str = 'frozen'
    include_modern: bool = True
    include_generators: bool = False
    n_jobs: int = 4
    device: str = 'cpu'

    def __post_init__(self):
        if self.mode not in {'consult', 'recalculate', 'retrain'}:
            raise ValueError('mode: consult, recalculate ou retrain')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', self.run_id):
            raise ValueError('run_id deve ser um nome simples, sem caminhos')
        if not self.seasons or len(set(self.seasons)) != len(self.seasons) or not set(self.seasons) <= {'2223', '2324'}:
            raise ValueError('seasons deve conter 2223 e/ou 2324, sem repetição')
        if self.input_policy not in {'frozen', 'raw'}:
            raise ValueError('input_policy: frozen ou raw')
        if self.mode != 'retrain' and self.input_policy != 'frozen':
            raise ValueError('raw somente em retreino isolado')
        if self.n_jobs < 1:
            raise ValueError('n_jobs deve ser positivo')


class FinalPipeline:
    def __init__(self, settings: Settings | None = None, root: Path | None = None):
        self.settings = settings or Settings()
        self.root = (root or project_root()).resolve()
        self.out = self.root/'artifacts/reproductions'/self.settings.run_id/self.settings.mode
        self.work = self.out/'workspace' if self.settings.mode == 'retrain' else self.root
        self.python = Path(sys.executable)
        self.done: set[str] = set()
        self.tables: dict[str, pd.DataFrame] = {}

    def plan(self) -> pd.DataFrame:
        rows = [dict(group='inputs', operation='Preparar recortes a partir dos ortomosaicos' if self.settings.input_policy == 'raw'
                     else 'Verificar entradas congeladas e medidas de campo', trains_gan=False)]
        for group, label in [('main','Real, sintético e híbrido; seleção estrita por bloco'),
                             ('variants','Básico/robust, hinge/LSGAN e seleção multiscale'),
                             ('maps','Seleção de banda/GLCM/índices e ablação sem/com mapas'),
                             ('architectures','GANs modernas e quatro geradores (configurável)'),
                             ('figures','Figuras 1–7, três alvos, PNG/PDF/SVG em inglês'),
                             ('export','Tabelas, relatórios, hashes e pacote ZIP')]:
            rows.append(dict(group=group, operation=label, trains_gan=self.settings.mode == 'retrain' and group in GROUPS[:4]))
        return pd.DataFrame(rows)

    def preflight(self) -> pd.DataFrame:
        """Checks only; no folder creation and no training."""
        paths = [self.root/'pyproject.toml', self.root/'pytorch-CycleGAN-and-pix2pix/models/networks.py']
        for season in self.settings.seasons:
            paths.append(self.root/f'data/raw/safra_20{season[:2]}_20{season[2:]}/field/parametros_{season}_normalizado.xlsx')
            if self.settings.input_policy == 'frozen':
                indexes = (0,2) if season == '2324' else (1,3)
                paths += [self.root/PREPARED[i]/'manifest.csv' for i in indexes]
            else:
                paths += [self.root/f'data/raw/safra_20{season[:2]}_20{season[2:]}'/name for name in ('orthomosaics','geometry')]
            if self.settings.mode != 'retrain':
                for target in TARGETS:
                    source = source_directory(self.root, season, target)
                    paths += [source/n for n in ('summary_multiscale.csv','choices_multiscale.csv','oof_selected_multiscale.csv')]
        if self.settings.mode == 'retrain':
            paths.append(self.root/'artifacts/runs/2324_temporal_gan_value/results/metrics.csv') if '2324' in self.settings.seasons else None
            if self.settings.include_modern and '2324' in self.settings.seasons:
                paths.append(self.root/'.venv_gan_ablation/bin/python')
            if self.settings.include_generators and '2324' in self.settings.seasons:
                paths += [self.root/'.venv_generator_ablation/bin/python',
                          self.root/'artifacts/runs/2324_generator_ablation_e2000/setup/mamba_build_manifest.json']
        rows = [dict(path=str(p.relative_to(self.root)), available=p.exists()) for p in dict.fromkeys(paths)]
        missing = [r['path'] for r in rows if not r['available']]
        if missing:
            raise FileNotFoundError('Entradas necessárias ausentes:\n'+'\n'.join(missing))
        if self.settings.mode == 'retrain':
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('O retreino completo requer CUDA; consulta e recálculo podem usar CPU.')
        return pd.DataFrame(rows)

    def prepare(self):
        self.preflight()
        self.out.mkdir(parents=True, exist_ok=True)
        identity = asdict(self.settings)
        identity = json.loads(json.dumps(identity))
        path = self.out/'settings.json'
        if path.exists() and json.loads(path.read_text()) != identity:
            raise ValueError('Configuração diferente no mesmo run_id; escolha outro run_id para outro protocolo.')
        write(path, identity)
        versions = {}
        for name in ('numpy','pandas','scikit-learn','torch','matplotlib','nbformat'):
            try: versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: versions[name] = None
        write(self.out/'environment.json', dict(python=sys.version, executable=str(self.python), versions=versions,
              settings=identity, platform=sys.platform, cuda_visibility=os.environ.get('CUDA_VISIBLE_DEVICES')))
        self.plan().to_csv(self.out/'execution_plan.csv', index=False)
        if self.settings.mode == 'retrain':
            self._workspace()
        self.done.add('prepare')
        return self.plan()

    def _workspace(self):
        marker = self.work/'snapshot.json'
        files = [p for directory in ('src','scripts','configs') for p in (self.root/directory).rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts and p.suffix not in {'.pyc'}]
        files += [self.root/'pyproject.toml',self.root/'uv.lock']
        hashes = {str(p.relative_to(self.root)):sha(p) for p in files}
        if marker.exists():
            if json.loads(marker.read_text())['source_hashes'] != hashes:
                raise ValueError('O código mudou desde o snapshot; use outro run_id para não misturar execuções.')
            self.done.add('workspace');return
        self.work.mkdir(parents=True, exist_ok=True)
        for p in files:
            target = self.work/p.relative_to(self.root)
            target.parent.mkdir(parents=True, exist_ok=True);shutil.copy2(p,target)
        # Existing notebook names are needed by the legacy architecture reporters.
        for p in self.root.glob('Notebook*.ipynb'):
            shutil.copy2(p,self.work/p.name)
        for name in ('data','pytorch-CycleGAN-and-pix2pix'):
            target=self.work/name
            if not target.exists(): target.symlink_to(self.root/name,target_is_directory=True)
        (self.work/'artifacts/runs').mkdir(parents=True,exist_ok=True)
        # Historical 200-epoch comparisons are reference inputs, not reused new GAN weights.
        src=self.root/'artifacts/runs/2324_temporal_gan_value/results'
        if src.exists():
            target=self.work/'artifacts/runs/2324_temporal_gan_value/results'
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():target.symlink_to(src,target_is_directory=True)
        if self.settings.input_policy == 'frozen':
            for i,relative in enumerate(PREPARED):
                season='2324' if i in (0,2) else '2223'
                if season not in self.settings.seasons:continue
                dest=self.work/relative;dest.mkdir(parents=True,exist_ok=True)
                # Real copies keep resolved image paths inside the workspace for identity checks.
                subprocess.run(['cp','-aL','--reflink=auto',str(self.root/relative)+'/.',str(dest)],check=True)
        if self.settings.include_generators and '2324' in self.settings.seasons:
            src=self.root/'artifacts/runs/2324_generator_ablation_e2000/setup'
            shutil.copytree(src,self.work/'artifacts/runs/2324_generator_ablation_e2000/setup',dirs_exist_ok=True)
        if self.settings.input_policy == 'raw': self._command('raw_inputs','raw-inputs')
        write(marker, dict(source_hashes=hashes, source_root=str(self.root), input_policy=self.settings.input_policy))
        self.done.add('workspace')

    def _command(self, stage: str, worker: str, *args, interpreter: Path | None = None):
        """Subprocess stage with persistent logs, immutable identity and content-aware resume."""
        command=[str(interpreter or self.python),str(self.work/'scripts/run_pipeline_final.py'),'worker',worker,*map(str,args)]
        identity=dict(command=command, settings=asdict(self.settings), worker_sha=sha(self.work/'src/milho_experiment/final_pipeline.py'))
        identity=json.loads(json.dumps(identity))
        marker=self.out/'stages'/f'{stage}.json'
        if marker.exists():
            prior=json.loads(marker.read_text())
            if prior['identity']!=identity:raise ValueError(f'Identidade da etapa mudou: {stage}')
            if prior['state']=='complete' and all(Path(p).is_file() and sha(Path(p))==digest for p,digest in prior['outputs'].items()):
                print('Reutilizando etapa concluída:',stage,flush=True);return
        env={**os.environ,'PYTHONPATH':str(self.work/'src'), 'ABC_DATA_DIR':str(self.work/'data'),
             'ABC_ARTIFACTS_DIR':str(self.work/'artifacts'), 'ABC_PIX2PIX_DIR':str(self.work/'pytorch-CycleGAN-and-pix2pix'),
             'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':str(self.settings.n_jobs),
             'ABC_FINAL_SEASONS':','.join(self.settings.seasons),'ABC_FINAL_SOURCE':str(self.root),
             'ABC_FINAL_JOBS':str(self.settings.n_jobs),'ABC_FINAL_OUTPUT':str(self.out),
             'PYTORCH_ALLOC_CONF':'expandable_segments:True'}
        for key in ('ABC_STAGE4','ABC_STAGE5','ABC_TABLE','ABC_TARGETS','ABC_SEASON','ABC_GLCM_MAPS','ABC_GLCM_RANK','ABC_BASELINE_FEATURES'):
            env.pop(key,None)
        log=self.out/'logs'/f'{stage}.log';log.parent.mkdir(exist_ok=True)
        write(marker,dict(identity=identity,state='running',log=str(log)))
        print('Executando:',stage,'| log:',log,flush=True)
        try:
            with log.open('a') as handle:
                subprocess.run(command,cwd=self.work,env=env,stdout=handle,stderr=subprocess.STDOUT,check=True)
            receipt=self.out/'receipts'/f'{worker}.json'
            if not receipt.is_file():raise RuntimeError(f'Etapa sem comprovante de saída: {worker}')
            outputs=json.loads(receipt.read_text())['outputs']
            if not outputs:raise RuntimeError('Nenhum artefato produzido: '+worker)
            write(marker,dict(identity=identity,state='complete',outputs={p:sha(Path(p)) for p in outputs},log=str(log)))
        except BaseException:
            write(marker,dict(identity=identity,state='failed',error=traceback.format_exc(),log=str(log)))
            raise

    def execute(self, group: str):
        if group not in GROUPS:raise ValueError(group)
        if 'prepare' not in self.done:raise RuntimeError('Execute prepare() primeiro.')
        if group != 'main' and GROUPS[GROUPS.index(group)-1] not in self.done:
            raise RuntimeError('Execute as seções em ordem; falta '+GROUPS[GROUPS.index(group)-1])
        if self.settings.mode=='retrain':
            self._train_group(group)
        if group=='main':
            if self.settings.mode=='recalculate': self._command('saved_regressions','regressions')
            self.tables['main']=self.audit_main(self.work)
        elif group=='variants':
            self.tables['variants']=self.inventory_variants(self.work)
        elif group=='maps':
            self.tables['maps']=self.inventory_maps(self.work)
        elif group=='architectures':
            self.tables['architectures']=self.inventory_architectures(self.work)
            for name,filename in [('architecture_metrics','summary.csv'),('architecture_contrasts','contrasts.csv')]:
                frames=[]
                for row in self.tables['architectures'].itertuples():
                    path=Path(row.source)/filename
                    if row.complete and path.exists():
                        frame=pd.read_csv(path);frame['experiment']=row.experiment;frame['epochs']=row.epochs;frames.append(frame)
                self.tables[name]=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=['experiment','epochs'])
        elif group=='figures':
            figures=self.out/'figures'
            if self.settings.mode != 'consult':
                self._command('figures','figures',str(figures),self.settings.device)
            else:
                self._copy_figures(self.root/'artifacts/analysis/temporal_visual_comparison/com_clorofila',figures)
            self.figures=figures
        elif group=='export':
            self.export()
        self.done.add(group)
        return self.tables.get(group,pd.DataFrame([{'stage':group,'output':str(self.out)}]))

    def _train_group(self, group):
        if group=='main':
            for season in self.settings.seasons:
                self._command('main_'+season,'main-'+season)
            self._command('chlorophyll','chlorophyll')
        elif group=='variants':
            # Main workers train target-specific variants; this gate verifies all final selections.
            pass
        elif group=='maps':
            for season in self.settings.seasons:self._command('maps_'+season,'maps-'+season)
        elif group=='architectures' and '2324' in self.settings.seasons:
            if self.settings.include_modern:self._command('modern','modern',interpreter=self.root/'.venv_gan_ablation/bin/python')
            if self.settings.include_generators:self._command('generators','generators',interpreter=self.root/'.venv_generator_ablation/bin/python')

    def audit_main(self, root):
        from .temporal import paired_stratified_bootstrap_delta, build_season_records
        rows=[]
        for season in self.settings.seasons:
            stage=root/PREPARED[0 if season=='2324' else 1]
            table=root/f'data/raw/safra_20{season[:2]}_20{season[2:]}/field/parametros_{season}_normalizado.xlsx'
            field={r.fid:r for r in build_season_records(stage,table,season=season)}
            for target in TARGETS:
                source=source_directory(root,season,target)
                raw=pd.read_csv(source/'oof_selected_multiscale.csv').query('target == @target')
                if raw.duplicated(['scenario','seed','fid']).any():raise ValueError('Predições repetidas: '+str(source))
                expected=23 if season=='2223' and target=='CHL_total' else 24
                assert set(raw.seed)=={7,11,23} and set(raw.scenario)==set(SCENARIOS)
                assert len(raw)==expected*9 and np.isfinite(raw[['y','prediction']]).all().all()
                for _,d in raw.groupby(['seed','scenario']):
                    assert d.fid.nunique()==expected and set(d.outer_block)=={1,2,3,4}
                assert raw.groupby('fid').y.nunique().eq(1).all()
                assert raw.groupby('fid').outer_block.nunique().eq(1).all()
                for fid,d in raw.groupby('fid'):
                    np.testing.assert_allclose(d.y,field[fid].target(target))
                    assert d.outer_block.eq(field[fid].block).all()
                ensemble=raw.groupby(['fid','outer_block','y','scenario'],as_index=False).prediction.mean()
                summary=pd.read_csv(source/'summary_multiscale.csv').query('target == @target')
                for scenario in SCENARIOS:
                    d=ensemble[ensemble.scenario==scenario]
                    metrics=dict(r2=r2_score(d.y,d.prediction),rmse=mean_squared_error(d.y,d.prediction)**.5,mae=mean_absolute_error(d.y,d.prediction))
                    saved=summary.set_index('scenario').loc[scenario]
                    np.testing.assert_allclose(list(metrics.values()),saved[['r2','rmse','mae']].astype(float),rtol=1e-9,atol=1e-8)
                    rows.append(dict(season=season,target=target,scenario=scenario,n=expected,**metrics,source=str(source)))
                wide=ensemble.pivot(index=['fid','outer_block','y'],columns='scenario',values='prediction').reset_index()
                lo,hi=paired_stratified_bootstrap_delta(wide.y,wide.augment_real,wide.augment_hybrid,wide.outer_block)
                delta=r2_score(wide.y,wide.augment_hybrid)-r2_score(wide.y,wide.augment_real)
                saved=summary.set_index('scenario').loc['hybrid_minus_real']
                np.testing.assert_allclose([delta,lo,hi],saved[['r2','ci95_low','ci95_high']].astype(float),atol=1e-9)
                rows.append(dict(season=season,target=target,scenario='hybrid_minus_real',n=expected,r2=delta,ci95_low=lo,ci95_high=hi,source=str(source)))
        return pd.DataFrame(rows)

    def inventory_variants(self, root):
        rows=[]
        for season in self.settings.seasons:
            for target in TARGETS:
                source=source_directory(root,season,target)
                for stage in ('robust','loss','multiscale'):
                    path=source/f'summary_{stage}.csv'
                    if path.exists():
                        d=pd.read_csv(path).query('target == @target').copy();d['season']=season;d['stage']=stage;d['kind']='internal_selection';rows.append(d)
                # Corrected 23/24 keeps individual variants under variants/.
                variants=source/'variants' if (source/'variants').is_dir() else source
                runs=sorted(p for p in variants.glob(f'*/{target.lower()}') if p.is_dir())
                if target=='CHL_total':runs=sorted(p for p in variants.glob('*/chl_total') if p.is_dir())
                if not (source/'variants').is_dir():
                    baseline=source.parent/'baseline'/('chl_total' if target=='CHL_total' else target.lower())
                    if baseline.is_dir():runs.append(baseline)
                for run in runs:
                    path=next((run/name for name in ('metrics_comparison.csv','summary.csv') if (run/name).is_file()),None)
                    if path is None:continue
                    d=pd.read_csv(path)
                    if 'arm' in d:d=d[d.arm=='strict']
                    d=d.copy();d['target']=target;d['season']=season;d['stage']=path.parents[1].name;d['kind']='individual_variant';rows.append(d)
        return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()

    def inventory_maps(self, root):
        rows=[]
        for season in self.settings.seasons:
            for target in TARGETS:
                if target=='CHL_total':path=root/'artifacts/runs/chlorophyll_r5_fresh'/season/'glcm_gan/summary.csv'
                else:path=root/('artifacts/runs/2324_parcel131_only/glcm_band_gan/summary.csv' if season=='2324' else 'artifacts/runs/2223_r5_replication/glcm_gan/summary.csv')
                if path.is_file():
                    frame=pd.read_csv(path).query('target == @target')
                    if set(frame.arm)!={'sem_mapas','com_mapas'}:raise ValueError('Braços de mapas incompletos: '+str(path))
                    for item in frame.to_dict('records'):
                        rows.append(dict(season=season,state='complete',source=str(path),**item))
                else:rows.append(dict(season=season,target=target,state='missing',source=str(path)))
        return pd.DataFrame(rows)

    def inventory_architectures(self, root):
        rows=[]
        for key,relative in ARCHITECTURES.items():
            directory=root/'artifacts/runs'/relative
            state=json.loads((directory/'status.json').read_text()) if (directory/'status.json').exists() else {'phase':'missing'}
            completed=(directory/'completion.json').is_file()
            if completed:
                marker=json.loads((directory/'completion.json').read_text());completed=marker.get('complete',True)
            completed=bool(completed and state.get('phase')=='complete' and (directory/'summary.csv').is_file())
            frozen=json.loads((directory/'preflight.json').read_text()) if (directory/'preflight.json').is_file() else {}
            rows.append(dict(experiment=key,state=state.get('phase'),complete=completed,epochs=frozen.get('epochs'),source=str(directory),
                             selected_for_retraining=self.settings.include_modern if key=='modern' else self.settings.include_generators))
        return pd.DataFrame(rows)

    def _copy_figures(self, source, output):
        for season in self.settings.seasons:
            d=source/season;manifest=json.loads((d/'proveniencia.json').read_text())
            for name,digest in manifest['outputs'].items():
                assert sha(d/name)==digest,'Figura não confere com proveniência: '+str(d/name)
            shutil.copytree(d,output/season,dirs_exist_ok=True)

    def export(self):
        tables=self.out/'tables';tables.mkdir(exist_ok=True)
        for name,frame in self.tables.items():frame.to_csv(tables/f'{name}.csv',index=False)
        # Architecture results are included only with completed scientific markers.
        for row in self.tables['architectures'].itertuples():
            if not row.complete:continue
            source=Path(row.source);dest=self.out/'architecture_results'/row.experiment
            dest.mkdir(parents=True,exist_ok=True)
            for p in source.iterdir():
                if p.is_file() and p.suffix in {'.csv','.json','.md','.png','.pdf','.svg'}:shutil.copy2(p,dest/p.name)
        missing_maps=self.tables['maps'].query('state != "complete"')[['season','target']].to_dict('records')
        incomplete_arch=self.tables['architectures'].query('complete == False')[['experiment','state']].to_dict('records')
        text='# Pipeline final consolidada\n\n'
        text+=f'Modo: {self.settings.mode}. Safras: {", ".join(self.settings.seasons)}.\n\n'
        text+='Alvos R5: biomassa, produtividade e clorofila. Quatro blocos externos e sementes 7/11/23. Teste sempre com R5 real. Correções e contagens de cada protocolo são preservadas.\n\n'
        text+='Consulta verifica predições e bootstrap; recalculate também reconstrói os 216 regressores principais salvos e as figuras sem treinar GANs; retrain executa os treinos em workspace isolado. Recálculo não repete a busca de hiperparâmetros.\n\n'
        text+=f'Ablações de mapas ausentes: {missing_maps}. Experimentos incompletos/cancelados: {incomplete_arch}. Ausência não é resultado zero.\n\n'
        text+='Retreino usa recortes congelados por padrão; input_policy=raw refaz recortes e cubos a partir dos ortomosaicos, podendo alterar os resultados históricos. Reprodutibilidade de treino GPU é avaliada por métricas/tolerâncias, sem garantia de igualdade bit a bit.\n'
        (self.out/'RELATORIO.md').write_text(text)
        code_paths=['src/milho_experiment/final_pipeline.py','scripts/run_pipeline_final.py',
                    'scripts/criar_notebook_pipeline_final.py','scripts/gerar_figuras_com_clorofila.py']
        for relative in code_paths:
            target=self.out/'reproduction_code'/relative
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(self.root/relative,target)
        inputs={}
        for row in self.tables['main'][['season','target','source']].drop_duplicates().itertuples():
            directory=Path(row.source)
            for name in ('summary_multiscale.csv','choices_multiscale.csv','oof_selected_multiscale.csv'):
                path=directory/name;inputs[str(path)]=sha(path)
            table=self.work/f'data/raw/safra_20{row.season[:2]}_20{row.season[2:]}/field/parametros_{row.season}_normalizado.xlsx'
            inputs[str(table)]=sha(table)
        manifest=dict(input_hashes=inputs,settings=asdict(self.settings),consultation_complete=True,scientific_coverage_complete=not missing_maps and not incomplete_arch,
                      missing_maps=missing_maps,incomplete_architectures=incomplete_arch,
                      outputs={str(p.relative_to(self.out)):sha(p) for p in sorted(self.out.rglob('*'))
                               if p.is_file() and 'workspace' not in p.relative_to(self.out).parts and p.name not in {'manifest.json'} and p.suffix!='.zip'})
        write(self.out/'manifest.json',manifest)
        archive=self.out.parent/f'{self.settings.mode}_exports'
        # Export only results, never model checkpoints or the training workspace.
        import zipfile
        with zipfile.ZipFile(archive.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.out.rglob('*')):
                if p.is_file() and 'workspace' not in p.relative_to(self.out).parts:z.write(p,p.relative_to(self.out))
        print('Resultados:',self.out,'\nZIP:',archive.with_suffix('.zip'),flush=True)


def worker(name: str, arguments: Sequence[str]):
    """Runs only in subprocesses; every successful worker writes an output receipt."""
    root=project_root();seasons=os.environ.get('ABC_FINAL_SEASONS','2324,2223').split(',')
    output=Path(os.environ['ABC_FINAL_OUTPUT']);jobs=os.environ.get('ABC_FINAL_JOBS','4')
    results=[]
    def child(script,*args,env=None):
        subprocess.run([sys.executable,str(root/'scripts'/script),*map(str,args)],cwd=root,env=env,check=True)
    def module(module_name,*args):subprocess.run([sys.executable,'-m',module_name,*map(str,args)],cwd=root,check=True)
    def load_script(filename):
        import importlib.util
        spec=importlib.util.spec_from_file_location('final_'+filename.replace('.','_'),root/'scripts'/filename)
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    runs=root/'artifacts/runs'
    if name=='raw-inputs':
        for season in seasons:
            data=root/f'data/raw/safra_20{season[:2]}_20{season[2:]}'
            geometry=data/'geometry'/('Shape_parcelas23_24.shp' if season=='2324' else 'Shape_parcelas_2223.shp')
            stage=root/PREPARED[0 if season=='2324' else 1]
            module('milho_experiment.pipeline.stage_04_phenology.stage4_phenology','--ortho-dir',data/'orthomosaics','--shapefile',geometry,'--out',stage,'--size','256')
            band=root/PREPARED[2 if season=='2324' else 3]
            module('milho_experiment.pipeline.stage_03_attributes.build_5band','--ortho-dir',data/'orthomosaics','--shapefile',geometry,'--out',band,'--safra',season,'--size','256')
            results += [stage/'manifest.csv',band/'manifest.csv']
    elif name=='main-2324':
        from .pipeline.stage_08_scenarios import strict_gan_regression as strict
        # Recreate the historical-controlled strict run using its original configuration.
        for suffix in ('e2000','productivity_e2000'):
            child('abc_run.py','--config',root/f'configs/stages/08_scenarios/2324_strict_gan_regression_{suffix}.toml','--check-inputs')
        pix=load_script('run_pix2pix_ablation.py')
        for variant in ('robust','hinge','lsgan','multiscale_vanilla','multiscale_lsgan'):
            # CLI parsing is kept in the upstream script; worker command enables one variant explicitly.
            from types import SimpleNamespace
            args=SimpleNamespace(out=runs/'2324_pix2pix_ablation',targets=['Biomassa','Produtividade'],device='cuda',n_jobs=int(jobs),
                 baseline_biomass=runs/'2324_strict_gan_regression_e2000/results',baseline_productivity=runs/'2324_strict_gan_regression_productivity_e2000/results',
                 reference_biomass=runs/'2324_temporal_gan_value/results',reference_productivity=runs/'2324_temporal_gan_value/results')
            pix.run_variant(args,variant)
        # Corrected maps have a separate dependency; main summaries need only these stages.
        for stage in ('prepare','regress','assemble'):child('consolidar_correcao_parcela131.py',stage,'--workers',jobs)
        results=[runs/'2324_parcel131_only'/n for n in ('summary_multiscale.csv','oof_selected_multiscale.csv','choices_multiscale.csv')]
    elif name=='main-2223':
        from . import season_2223 as s
        dest=runs/'2223_r5_replication'
        recs=s.prepare(dest);s.real_baseline(recs,dest);s.run_baselines(dest);s.run_variants(dest)
        results=[dest/'pix2pix_ablation'/n for n in ('summary_multiscale.csv','oof_selected_multiscale.csv','choices_multiscale.csv')]
    elif name=='chlorophyll':
        child('run_chlorophyll_r5_fresh.py','all','--seasons',*seasons)
        results=[runs/'chlorophyll_r5_fresh'/s/'completion.json' for s in seasons]
    elif name.startswith('maps-'):
        season=name.split('-')[1]
        if season=='2324':
            env={**os.environ,'ABC_SEASON':'2324','ABC_TARGETS':'Biomassa,Produtividade',
                 'ABC_STAGE4':str(root/PREPARED[0]),'ABC_STAGE5':str(root/PREPARED[2]),
                 'ABC_TABLE':str(root/'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx'),
                 'ABC_GLCM_MAPS':str(runs/'2324_glcm_band_selection/results/maps'),
                 'ABC_GLCM_RANK':str(runs/'2324_glcm_band_selection/results/attribute_ranking.csv'),
                 'ABC_BASELINE_FEATURES':str(runs/'2324_strict_gan_regression_e2000/results/features')}
            selection=runs/'2324_glcm_band_selection/results';dest=runs/'2324_glcm_band_gan/results'
        else:
            from . import season_2223 as s
            dest=runs/'2223_r5_replication/glcm_gan';selection=runs/'2223_r5_replication/glcm_selection'
            env=s.environment(runs/'2223_r5_replication')
        child('select_glcm_band_maps.py','prepare','--out',selection,'--device','cuda',env=env)
        child('select_glcm_band_maps.py','rank','--out',selection,env=env)
        child('run_glcm_band_gan.py','--out',dest,'--device','cuda',env=env)
        if season=='2324':child('consolidar_correcao_parcela131.py','glcm')
        results=[(runs/'2324_parcel131_only/glcm_band_gan' if season=='2324' else dest)/'summary.csv']
    elif name=='modern':
        from . import modern_gan_ablation as runtime
        runtime.run(runs/ARCHITECTURES['modern'],recipe=dict(fixed_epochs=250,architectures=['pix2pix_unet','anyir_gan'],reuse_historical=False,runtime_unlimited=True,max_seconds=None))
        results=[runs/ARCHITECTURES['modern']/'completion.json']
    elif name=='generators':
        child('run_generator_ablation.py','run')
        results=[runs/ARCHITECTURES['generators']/'completion.json']
    elif name=='regressions':
        import warnings
        from sklearn.base import clone
        plots=load_script('gerar_figuras_com_clorofila.py')
        from .pipeline.stage_08_scenarios import stage12_temporal_gan_value as temporal
        rows=[];checks=[]
        for season in seasons:
            package=plots.Package(season,output/'recalculated','cpu')
            for target in TARGETS:
                records=package.records[target]
                for seed in (7,11,23):
                    for outer in (1,2,3,4):
                        run,variant=package.selected(target,outer)
                        train=[r for r in records if r.block!=outer];test=[r for r in records if r.block==outer]
                        blocks=sorted({r.block for r in train})
                        train_bundle={r.fid:{kind:package.vector(run,records,[b for b in blocks if b!=r.block],seed,r.fid,kind)
                                            for kind in ('T','S')} for r in train}
                        test_bundle={r.fid:{'T':package.vector(run,records,blocks,seed,r.fid,'T')} for r in test}
                        for scenario in SCENARIOS:
                            x,y,_,xt=temporal.scenario_matrices(scenario,train,test,train_bundle,test_bundle,target,False)
                            saved=json.loads((run/f'selection_strict_{scenario}_o{outer}_s{seed}.json').read_text())
                            model=next(est for name,est,_ in temporal._model_searches(seed+outer,x.shape[1],len(x)) if name==saved['model'])
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore');model=clone(model).set_params(**saved['params']).fit(x,y)
                            pred=np.asarray(model.predict(xt)).ravel()
                            original=package.predictions.query('target == @target and scenario == @scenario and seed == @seed and outer_block == @outer').set_index('fid').loc[[r.fid for r in test],'prediction'].to_numpy()
                            np.testing.assert_allclose(pred,original,rtol=1e-5,atol=1e-3)
                            checks.append(dict(season=season,target=target,scenario=scenario,outer=outer,seed=seed,max_difference=float(abs(pred-original).max())))
                            print('RECONSTRUCTED',season,target,scenario,outer,seed,flush=True)
                            rows.extend(dict(season=season,target=target,scenario=scenario,outer=outer,seed=seed,fid=r.fid,y=r.target(target),prediction=float(p)) for r,p in zip(test,pred))
        dest=output/'recalculated';dest.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(dest/'predictions.csv',index=False)
        pd.DataFrame(checks).to_csv(dest/'reconstruction_audit.csv',index=False)
        results=[dest/'predictions.csv',dest/'reconstruction_audit.csv']
    elif name=='figures':
        destination=Path(arguments[0]);device=arguments[1]
        child('gerar_figuras_com_clorofila.py','--seasons',*seasons,'--out',destination,'--device',device)
        results=[p for s in seasons for p in (destination/s).rglob('*') if p.is_file()]
    else:raise ValueError('worker desconhecido: '+name)
    if not results or not all(p.is_file() for p in results):raise RuntimeError('Etapa incompleta: '+name)
    write(output/'receipts'/f'{name}.json',dict(outputs=[str(p) for p in results]))
