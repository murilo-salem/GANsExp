"""Budgeted, strict R5 comparison of adversarial temporal generators.

Use the isolated modern-GAN environment; never changes historical caches.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .modern_gans import ARCHITECTURES, CONFIGS, adversarial_step, make_generator
from .parcel131_correction import POLICY, corrected_cire
from .temporal import assert_disjoint, build_records, load_record, paired_stratified_bootstrap_delta
from .pipeline.stage_06_datasets.stage6_features_ortho import parcel_features
from .pipeline.stage_08_scenarios import strict_gan_regression as strict

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'artifacts/runs/2324_modern_gan_ablation_6h'
MODULE_NAME = 'milho_experiment.modern_gan_ablation'
BASELINE = ROOT / 'artifacts/runs/2324_parcel131_only/variants/baseline'
SCENARIOS = strict.SCENARIOS
TARGETS = ('Produtividade', 'Biomassa')
SEEDS = (7, 11, 23)
EPOCH_GRID = (2000, 1500, 1000, 750, 500, 250)
STOP_REQUESTED = False


class BudgetExpired(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    strict.write_json(path, value)


def status(out, phase, **values):
    write(out / 'status.json', {'phase': phase, 'updated_utc': utc(), **values})
    print(json.dumps({'phase': phase, **values}), flush=True)


def check_deadline(deadline):
    if STOP_REQUESTED or (deadline is not None and time.time() >= deadline):
        raise BudgetExpired('Execution budget expired or termination requested')


def load_records():
    recs = build_records(ROOT / 'artifacts/archive/legacy/pipeline/stage4_2324',
                         ROOT / 'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx', 'R5')
    if len(recs) != 24 or pd.Series([r.block for r in recs]).value_counts().to_dict() != {1:6, 2:6, 3:6, 4:6}:
        raise ValueError('Expected 24 parcels in four blocks')
    return recs


def subsets():
    return [c for size in (1, 2, 3) for c in combinations((1, 2, 3, 4), size)]


def choose_epochs(seconds_per_step, budget_seconds, *, reuse_control=True):
    """Complete 14-subset, three-seed design; never chooses using R²."""
    for epochs in EPOCH_GRID:
        timings = {k:v for k,v in seconds_per_step.items()
                   if not (reuse_control and epochs == 2000 and k == 'pix2pix_unet')}
        estimate = 1.3 * epochs * 46 * len(SEEDS) * sum(timings.values())
        if estimate <= budget_seconds:
            return epochs, estimate
    raise ValueError('Even 250 matched epochs do not fit; do not reduce folds or seeds silently')


def identity(architecture, blocks, seed, epochs, protocol):
    return {'schema': 1, 'architecture': architecture, 'config': CONFIGS[architecture],
            'train_blocks': list(blocks), 'seed': seed, 'epochs': epochs,
            'protocol_sha256': protocol['fingerprint'], 'correction': POLICY,
            'input_channels': 12, 'output_channels': 3, 'precision': 'float32',
            'adversarial': 'vanilla', 'lambda_l1': 100., 'batch_size': 4}


def benchmark(architecture, output):
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    strict.original._seed_everything(7)
    generator = make_generator(architecture).cuda()
    from .pix2pix import enable_imports
    enable_imports()
    from models.networks import define_D
    discriminator = define_D(15, 64, 'basic', norm='batch').cuda()
    og = torch.optim.Adam(generator.parameters(), 2e-4, betas=(.5,.999))
    od = torch.optim.Adam(discriminator.parameters(), 2e-4, betas=(.5,.999))
    source = torch.rand(4,12,256,256,device='cuda')*2-1
    target = torch.rand(4,3,256,256,device='cuda')*2-1
    with torch.no_grad():
        sample = generator(source)
        assert sample.shape == target.shape and torch.isfinite(sample).all()
        assert sample.min() >= -1 and sample.max() <= 1
    del sample
    before_g = next(generator.parameters()).detach().clone()
    before_d = next(discriminator.parameters()).detach().clone()
    for i in range(2):
        adversarial_step(generator, discriminator, source, target, og, od, check_gradients=i==0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for _ in range(5):
        losses = adversarial_step(generator, discriminator, source, target, og, od)
    torch.cuda.synchronize()
    seconds = (time.monotonic()-started)/5
    assert not torch.equal(before_g, next(generator.parameters()))
    assert not torch.equal(before_d, next(discriminator.parameters()))
    write(output, {'architecture': architecture, 'available': True, 'seconds_per_step': seconds,
                   'parameters': sum(p.numel() for p in generator.parameters()),
                   'peak_memory_bytes': torch.cuda.max_memory_allocated(), 'losses': losses,
                   'generator_updated': True, 'discriminator_updated': True,
                   'torch': torch.__version__, 'cuda': torch.version.cuda})


def preflight(out, protocol):
    result = {}
    architectures = protocol.get('architectures', ('pix2pix_unet', 'anyir_gan', 'mambairv2_gan'))
    for architecture in architectures:
        path = out / 'preflight' / f'{architecture}.json'
        log = path.with_suffix('.log')
        path.parent.mkdir(parents=True, exist_ok=True)
        with log.open('w') as handle:
            try:
                task = subprocess.run([sys.executable, '-m', MODULE_NAME, 'benchmark',
                                       '--architecture', architecture, '--out', str(path)],
                                      cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                      timeout=protocol.get('benchmark_timeout', 180), check=False)
                if task.returncode:
                    write(path, {'architecture': architecture, 'available': False,
                                 'reason': f'Benchmark exited {task.returncode}', 'log': str(log)})
            except subprocess.TimeoutExpired:
                write(path, {'architecture': architecture, 'available': False,
                             'reason': f"Compatibility/benchmark timeout ({protocol.get('benchmark_timeout', 180)}s)",
                             'log': str(log)})
        result[architecture] = json.loads(path.read_text())
        build_log=out/'setup/mamba_install.log'
        if architecture=='mambairv2_gan' and not result[architecture]['available'] and build_log.exists():
            result[architecture]['build_log']=str(build_log)
    if protocol.get('fixed_epochs'):
        failed = [a for a, info in result.items() if not info['available']]
        if failed:
            write(out / 'preflight_failed.json', result)
            raise RuntimeError(f'All requested generators must pass preflight: {failed}')
        epochs = protocol['fixed_epochs']
        frozen = {'architectures': list(architectures), 'epochs': epochs,
                  'estimated_training_seconds_with_margin': 1.3 * epochs * 46 * len(SEEDS) *
                      sum(v['seconds_per_step'] for v in result.values()),
                  'training_deadline_unix': None, 'results': result,
                  'selection_uses_external_performance': False}
        write(out / 'preflight.json', frozen)
        return frozen
    if not result['pix2pix_unet']['available'] or not result['anyir_gan']['available']:
        raise RuntimeError('Pix2Pix and AnyIR must both pass preflight; see preflight logs')
    seconds = {k:v['seconds_per_step'] for k,v in result.items() if v['available']}
    budget = min(4.5*3600, protocol['deadline_unix']-time.time()-70*60)
    try:
        epochs, estimate = choose_epochs(seconds, budget)
    except ValueError:
        if 'mambairv2_gan' not in seconds:
            raise
        result['mambairv2_gan'].update(available=False, reason='Complete matched design does not fit budget')
        seconds.pop('mambairv2_gan')
        epochs, estimate = choose_epochs(seconds, budget)
    frozen = {'architectures': list(seconds), 'epochs': epochs,
              'estimated_training_seconds_with_margin': estimate,
              'training_deadline_unix': min(time.time()+4.5*3600, protocol['deadline_unix']-70*60),
              'results': result, 'selection_uses_external_performance': False}
    write(out / 'preflight.json', frozen)
    return frozen


def validate_historical_control(protocol):
    saved=json.loads((BASELINE/'produtividade/experiment.json').read_text())
    expected={str((ROOT/p).resolve()):value for p,value in protocol['inputs'].items()}
    for key,value in {'input_sha256':expected,'table_sha256':protocol['table_sha256'],
                      'epochs':2000,'batch_size':4,'aux_names':[],'horizon':'R5','seeds':list(SEEDS)}.items():
        if saved.get(key)!=value:raise ValueError(f'Historical control differs in {key}')
    if saved.get('gan_variant'):
        raise ValueError('Historical control is not vanilla Pix2Pix')


def real_features(recs, out):
    cache = out / 'real_features.npz'
    names = sorted(parcel_features(np.ones((16,16,3),np.float32)))
    if cache.exists():
        with np.load(cache) as z:
            return {r.fid: {k:z[f'{r.fid}_{k}'].copy() for k in ('H','T')} for r in recs}, names
    real = {}
    for r in recs:
        history, target = load_record(r)
        features = parcel_features(target)
        corrected, mask = corrected_cire(target, fid=r.fid, stage='R5', kind='T', original=features['CIrededge'])
        if r.fid == 131 and mask.sum() != 5:
            raise ValueError('Parcel131 validity mask changed')
        features['CIrededge'] = corrected
        real[r.fid] = {'T':np.array([features[k] for k in names]),
                       'H':np.concatenate([strict.original._feature_vector(a) for a in history])}
    atomic_npz(cache, {f'{fid}_{key}':array for fid,b in real.items() for key,array in b.items()})
    write(out / 'feature_names.json', names)
    return real, names


def atomic_npz(path, arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def train_unit(train, architecture, spec, checkpoint, deadline, progress, *, device='cuda'):
    device=torch.device(device)
    strict.original._seed_everything(spec['seed'])
    generator = make_generator(architecture).to(device)
    from .pix2pix import enable_imports
    enable_imports()
    from models.networks import define_D
    discriminator = define_D(15,64,'basic',norm='batch').to(device)
    og = torch.optim.Adam(generator.parameters(),2e-4,betas=(.5,.999))
    od = torch.optim.Adam(discriminator.parameters(),2e-4,betas=(.5,.999))
    dataset = strict.original._TemporalTorchDataset(train,(),286,256,spec['seed']).dataset
    shuffle = torch.Generator().manual_seed(spec['seed'])
    loader = DataLoader(dataset,batch_size=4,shuffle=True,generator=shuffle,num_workers=0)
    initial_epoch, seconds, history = 0, 0., []
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location=device,weights_only=True)
        if state['identity'] != spec:
            raise ValueError(f'Incompatible checkpoint: {checkpoint}')
        generator.load_state_dict(state['state_dict'])
        discriminator.load_state_dict(state['discriminator'])
        og.load_state_dict(state['optimizer_g']);od.load_state_dict(state['optimizer_d'])
        initial_epoch = state['completed_epochs'];seconds=state['training_seconds'];history=state['history']
        torch.set_rng_state(state['torch_rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        shuffle.set_state(state['shuffle_rng'].cpu())
        dataset.generator.set_state(state['augment_rng'].cpu())
    generator.train();discriminator.train()
    started = time.monotonic()
    completed = initial_epoch
    def persist():
        save_checkpoint(checkpoint, {'identity':spec, 'state_dict':generator.state_dict(),
            'discriminator':discriminator.state_dict(), 'optimizer_g':og.state_dict(), 'optimizer_d':od.state_dict(),
            'completed_epochs':completed, 'training_seconds':seconds+time.monotonic()-started,
            'history':history, 'torch_rng':torch.get_rng_state(),
            'cuda_rng':torch.cuda.get_rng_state() if device.type=='cuda' else None,
            'shuffle_rng':shuffle.get_state(), 'augment_rng':dataset.generator.get_state()})
    try:
        for epoch in range(initial_epoch,spec['epochs']):
            check_deadline(deadline)
            metrics=[]
            for i,(source,target) in enumerate(loader):
                # Finish epochs atomically; interruption replays from the preceding
                # completed checkpoint rather than saving a half-consumed loader.
                metrics.append(adversarial_step(generator,discriminator,source.to(device),target.to(device),og,od,
                                                check_gradients=epoch==0 and i==0))
            completed=epoch+1
            if completed==1 or completed%25==0 or completed==spec['epochs']:
                item={'epoch':completed, **{k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]}}
                history.append(item)
                progress(completed,seconds+time.monotonic()-started,item)
            if completed%50==0 or completed==spec['epochs']:
                persist()
    except BudgetExpired:
        persist()
        raise
    persist()
    del discriminator,og,od
    return generator.eval()


def feature_unit(recs, real, names, architecture, blocks, seed, frozen, protocol, out):
    epochs=frozen['epochs'];spec=identity(architecture,blocks,seed,epochs,protocol)
    train=[r for r in recs if r.block in blocks]
    excluded=[r for r in recs if r.block not in blocks]
    spec['train_fids']=sorted(r.fid for r in train)
    key='blocks'+'-'.join(map(str,blocks))+f'_s{seed}_e{epochs}'
    directory=out/'models'/architecture
    directory.mkdir(parents=True,exist_ok=True)
    prefix=directory/key
    manifest=prefix.with_suffix('.json');cache=prefix.with_suffix('.npz');checkpoint=prefix.with_suffix('.pth')
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError(f'Incompatible feature identity: {manifest}')
    write(manifest,spec)
    if cache.exists():
        return
    check_deadline(frozen['training_deadline_unix'])
    reused = architecture=='pix2pix_unet' and epochs==2000 and protocol.get('reuse_historical', True)
    if reused:
        source_prefix=BASELINE/'produtividade/features'/key
        old_meta=json.loads(source_prefix.with_suffix('.json').read_text())
        if (old_meta['train_fids'] != spec['train_fids'] or old_meta['seed'] != seed or
                old_meta['epochs']!=epochs or old_meta['aux_names']):
            raise ValueError('Incompatible historical Pix2Pix identity')
        source=source_prefix.with_suffix('.pth')
        payload=torch.load(source,map_location='cuda',weights_only=True)
        if payload['epochs']!=epochs or payload['train_fids']!=spec['train_fids']:
            raise ValueError('Historical weights have incompatible training parcels')
        generator=make_generator(architecture).cuda()
        generator.load_state_dict(payload['state_dict']);generator.eval()
        if not checkpoint.exists():checkpoint.symlink_to(source.resolve())
    else:
        generator=train_unit(train,architecture,spec,checkpoint,frozen['training_deadline_unix'],
            lambda epoch,seconds,metrics:status(out,'training',architecture=architecture,key=key,epoch=epoch,
                                              epochs=epochs,unit_seconds=seconds,losses=metrics))
    check_deadline(protocol['deadline_unix'])
    with torch.backends.cudnn.flags(enabled=reused):
        fakes=strict.original.generate(generator,excluded,(),torch.device('cuda'))
    del generator
    torch.cuda.empty_cache()
    arrays={'fids':np.array([r.fid for r in excluded])}; image_rows=[];attribute_rows=[]
    ci=names.index('CIrededge')
    with np.load(source_prefix.with_suffix('.npz')) if reused else _empty_archive() as previous:
        for r in excluded:
            fake=fakes[r.fid]; features=parcel_features(fake)
            synthetic=np.array([features[k] for k in names],dtype=float)
            if reused:
                # Keep historical synthetic attributes exactly; inference is used
                # for independent image diagnostics, not to perturb the control.
                synthetic=previous[f'{r.fid}_S'].copy()
            arrays.update({f'{r.fid}_H':real[r.fid]['H'],f'{r.fid}_T':real[r.fid]['T'],f'{r.fid}_S':synthetic})
            if len(blocks)==3:
                _,target=load_record(r);valid=np.any(target!=0,axis=-1)
                from .indices import rrenir_indices
                mask=rrenir_indices(fake)['NDVI']>.3
                if mask.sum()<200:mask=np.ones(mask.shape,bool)
                image_rows.append({'architecture':architecture,'seed':seed,'fid':r.fid,'outer_block':r.block,
                    'spectral_mae':float(np.abs(fake[valid]-target[valid]).mean()),
                    'ssim':strict.ssim_11(target,fake,valid),'synthetic_ciredge':float(synthetic[ci]),
                    'real_ciredge':float(real[r.fid]['T'][ci]),
                    'invalid_rededge_selected':int((mask&(fake[...,1]<=0)).sum())})
                for index,name in enumerate(names):
                    attribute_rows.append(dict(architecture=architecture,seed=seed,fid=r.fid,outer_block=r.block,
                                               attribute=name,real=float(real[r.fid]['T'][index]),
                                               synthetic=float(synthetic[index])))
    if image_rows:pd.DataFrame(image_rows).to_csv(prefix.with_suffix('.image.csv'),index=False)
    if attribute_rows:pd.DataFrame(attribute_rows).to_csv(prefix.with_suffix('.attributes.csv'),index=False)
    atomic_npz(cache,arrays)
    write(prefix.with_suffix('.provenance.json'), {'identity':spec,'historical_control_reused':reused,
          'source':str(source_prefix) if reused else None,
          'completed_utc':utc(),'mask_scope':'131_T.CIrededge only'})


class _empty_archive:
    def __enter__(self):return None
    def __exit__(self,*args):return False


class ReadOnlyFeatures:
    """Fold-local reader. Missing caches fail instead of triggering unseen fits."""
    def __init__(self,recs,out,architecture,seed,epochs,protocol):
        self.records=recs;self.out=out;self.architecture=architecture;self.seed=seed
        self.epochs=epochs;self.protocol=protocol;self.audit=[];self.memory={}

    def evaluation(self,train,validation):
        assert_disjoint(train,validation)
        blocks=tuple(sorted({r.block for r in train}))
        key='blocks'+'-'.join(map(str,blocks))+f'_s{self.seed}_e{self.epochs}'
        prefix=self.out/'models'/self.architecture/key
        expected=identity(self.architecture,blocks,self.seed,self.epochs,self.protocol)
        expected['train_fids']=sorted(r.fid for r in train)
        saved=json.loads(prefix.with_suffix('.json').read_text())
        if saved!=expected:raise ValueError('Feature cache provenance mismatch')
        if key not in self.memory:
            with np.load(prefix.with_suffix('.npz')) as z:
                self.memory[key]={int(fid):{k:z[f'{fid}_{k}'].copy() for k in ('H','T','S')} for fid in z['fids']}
        self.audit.append({**saved,'cache_key':key,'evaluation_fids':sorted(r.fid for r in validation)})
        return {r.fid:self.memory[key][r.fid] for r in validation}

    def crossfit(self,recs):
        result={}
        for block in sorted({r.block for r in recs}):
            result.update(self.evaluation([r for r in recs if r.block!=block],[r for r in recs if r.block==block]))
        return result


def evaluate(recs,out,protocol,frozen):
    path=out/'oof_predictions.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    for architecture in frozen['architectures']:
        for seed in SEEDS:
            features=ReadOnlyFeatures(recs,out,architecture,seed,frozen['epochs'],protocol)
            for target in TARGETS:
                for outer in (1,2,3,4):
                    train=[r for r in recs if r.block!=outer];test=[r for r in recs if r.block==outer]
                    for scenario in SCENARIOS:
                        deadline = protocol['deadline_unix']
                        check_deadline(deadline-5*60 if deadline is not None else None)
                        if any(r['architecture']==architecture and r['seed']==seed and r['target']==target and
                               r['outer_block']==outer and r['scenario']==scenario for r in rows):continue
                        train_bundle=features.crossfit(train);test_bundle=features.evaluation(train,test)
                        x,y,_,xt=strict.original.scenario_matrices(scenario,train,test,train_bundle,test_bundle,target,False)
                        audit=[];folds=strict.strict_folds(train,features,scenario,target,audit)
                        fitted,details=strict.select_regression(x,y,folds,seed=seed+outer,n_jobs=4)
                        unit=out/'regression'/architecture/target
                        write(unit/f'selection_{scenario}_o{outer}_s{seed}.json',details)
                        write(unit/f'isolation_{scenario}_o{outer}_s{seed}.json',audit)
                        for record,pred in zip(test,np.asarray(fitted.predict(xt)).ravel()):
                            rows.append({'architecture':architecture,'target':target,'seed':seed,'outer_block':outer,
                                         'fid':record.fid,'scenario':scenario,'y':record.target(target),'prediction':float(pred)})
                        pd.DataFrame(rows).to_csv(path,index=False)
                        status(out,'evaluating',architecture=architecture,target=target,seed=seed,outer_block=outer,scenario=scenario)
    frame=pd.DataFrame(rows)
    if len(frame)!=len(frozen['architectures'])*432 or frame.duplicated(['architecture','target','seed','fid','scenario']).any():
        raise ValueError('Incomplete/duplicated external predictions')
    ensemble=frame.groupby(['architecture','target','scenario','fid','outer_block','y'],as_index=False).prediction.mean()
    ensemble.to_csv(out/'oof_ensemble.csv',index=False)
    summary=[dict(architecture=a,target=t,scenario=s,n=len(d),**strict.metrics(d))
             for (a,t,s),d in ensemble.groupby(['architecture','target','scenario'])]
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    contrasts=[]
    for target in TARGETS:
        hybrid=ensemble[(ensemble.target==target)&(ensemble.scenario=='augment_hybrid')]
        wide=hybrid.pivot(index=['fid','outer_block','y'],columns='architecture',values='prediction').reset_index()
        for architecture in frozen['architectures']:
            if architecture=='pix2pix_unet':continue
            lo,hi=paired_stratified_bootstrap_delta(wide.y,wide.pix2pix_unet,wide[architecture],wide.outer_block)
            from sklearn.metrics import r2_score
            gain=r2_score(wide.y,wide[architecture])-r2_score(wide.y,wide.pix2pix_unet)
            contrasts.append(dict(target=target,architecture=architecture,contrast='hybrid_vs_matched_pix2pix',
                                  delta_r2=gain,ci95_low=lo,ci95_high=hi))
        for architecture in frozen['architectures']:
            d=ensemble[(ensemble.target==target)&(ensemble.architecture==architecture)]
            paired=d.pivot(index=['fid','outer_block','y'],columns='scenario',values='prediction').reset_index()
            lo,hi=paired_stratified_bootstrap_delta(paired.y,paired.augment_real,paired.augment_hybrid,paired.outer_block)
            contrasts.append(dict(target=target,architecture=architecture,contrast='hybrid_vs_real',
                delta_r2=r2_score(paired.y,paired.augment_hybrid)-r2_score(paired.y,paired.augment_real),ci95_low=lo,ci95_high=hi))
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    per_seed=[dict(architecture=a,target=t,scenario=s,seed=seed,**strict.metrics(d))
              for (a,t,s,seed),d in frame.groupby(['architecture','target','scenario','seed'])]
    pd.DataFrame(per_seed).to_csv(out/'metrics_per_seed.csv',index=False)
    for target in TARGETS:
        d=ensemble[(ensemble.target==target)&(ensemble.scenario=='augment_real')]
        wide=d.pivot(index='fid',columns='architecture',values='prediction')
        for architecture in frozen['architectures']:
            np.testing.assert_allclose(wide[architecture],wide.pix2pix_unet,rtol=1e-9,atol=1e-7)
    images=[pd.read_csv(p) for p in (out/'models').glob('*/*.image.csv')]
    images=pd.concat(images,ignore_index=True)
    images.to_csv(out/'image_metrics.csv',index=False)
    image_summary=images.groupby('architecture',as_index=False).agg(
        spectral_mae=('spectral_mae','mean'),ssim=('ssim','mean'),
        invalid_rededge_selected=('invalid_rededge_selected','sum'),
        max_synthetic_ciredge=('synthetic_ciredge','max'))
    for architecture in frozen['architectures']:
        values=frozen['results'][architecture]
        image_summary.loc[image_summary.architecture==architecture,'parameters']=values['parameters']
        image_summary.loc[image_summary.architecture==architecture,'peak_memory_bytes']=values['peak_memory_bytes']
        image_summary.loc[image_summary.architecture==architecture,'benchmark_step_seconds']=values['seconds_per_step']
    image_summary.to_csv(out/'image_summary.csv',index=False)
    attributes=pd.concat([pd.read_csv(p) for p in (out/'models').glob('*/*.attributes.csv')],ignore_index=True)
    attributes.to_csv(out/'attributes_external.csv',index=False)
    average=attributes.groupby(['architecture','attribute','fid'],as_index=False)[['real','synthetic']].mean()
    agreement=[]
    for (architecture,attribute),group in average.groupby(['architecture','attribute']):
        corr=float(np.corrcoef(group.real,group.synthetic)[0,1]) if group.real.std()>0 and group.synthetic.std()>0 else None
        agreement.append(dict(architecture=architecture,attribute=attribute,n=len(group),
                              pearson_r=corr,mae=float(np.abs(group.real-group.synthetic).mean())))
    pd.DataFrame(agreement).to_csv(out/'attribute_agreement.csv',index=False)
    costs=[]
    for path in (out/'models').glob('*/*.provenance.json'):
        item=json.loads(path.read_text());spec=item['identity']
        cp=path.with_name(path.name.replace('.provenance.json','.pth'))
        payload=torch.load(cp,map_location='cpu',weights_only=True)
        costs.append(dict(architecture=spec['architecture'],seed=spec['seed'],train_blocks=str(spec['train_blocks']),
                          epochs=payload.get('completed_epochs',payload.get('epochs')),
                          training_seconds=payload.get('training_seconds'),reused=item['historical_control_reused']))
        del payload
    pd.DataFrame(costs).to_csv(out/'training_cost.csv',index=False)


def report(out,complete):
    frozen=json.loads((out/'preflight.json').read_text()) if (out/'preflight.json').exists() else None
    lines=['# Ablação de GANs modernas — safra 2023/24', '',
           f'Estado: **{"concluída" if complete else "em execução ou incompleta"}**.','',
           'Produtividade é o alvo principal. O cenário mede aumento de dados: R5 real é usado no teste externo.',
           'A máscara existente afeta somente CIrededge real de fid=131/R5. Outras parcelas e sintéticos são preservados.',
           'AnyIR-GAN e MambaIRv2-GAN são adaptações experimentais com PatchGAN, não receitas GAN publicadas pelos autores.', '']
    if frozen:
        lines += [f'Épocas comuns: {frozen["epochs"]}. Sementes: 7/11/23. Quatro blocos externos; seleção interna estrita.',
                  'O orçamento foi escolhido por tempo medido, antes de consultar os resultados externos.', '']
        for architecture,info in frozen['results'].items():
            if not info['available']:lines.append(f'- {architecture}: indisponível/excluído — {info.get("reason")}; logs em preflight/.')
    if complete:
        summary=pd.read_csv(out/'summary.csv');contrasts=pd.read_csv(out/'contrasts.csv')
        lines+=['','| Alvo | GAN | Cenário | R² | RMSE | MAE |','|---|---|---|---:|---:|---:|']
        for r in summary.itertuples():lines.append(f'| {r.target} | {r.architecture} | {r.scenario} | {r.r2:.4f} | {r.rmse:.2f} | {r.mae:.2f} |')
        lines+=['','| Alvo | GAN | Contraste | ΔR² | IC95% |','|---|---|---|---:|---|']
        for r in contrasts.itertuples():lines.append(f'| {r.target} | {r.architecture} | {r.contrast} | {r.delta_r2:+.4f} | [{r.ci95_low:+.4f}; {r.ci95_high:+.4f}] |')
        lines+=['','Os contrastes são exploratórios, com bootstrap pareado de parcelas dentro de bloco e sem retreinamento.',
                'Os intervalos individuais não corrigem as comparações múltiplas; o ranking externo é descritivo.',
                'As referências históricas de 2.000 épocas são Pix2Pix fixo R² híbrido=0,563526 e seleção por bloco=0,544236.',
                'Quando o novo orçamento usa menos épocas, somente o controle retreinado com épocas equivalentes é comparação direta.']
        lines+=['','Diagnósticos separados: `image_summary.csv`, `attribute_agreement.csv`, `metrics_per_seed.csv` e `training_cost.csv`.',
                'Índices extremos sintéticos são contabilizados e preservados; não houve alteração da máscara fora de fid=131/R5 real.']
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
        for ax,target in zip(axes,TARGETS):
            d=summary[(summary.target==target)&(summary.scenario=='augment_hybrid')]
            bars=ax.bar(d.architecture,d.r2,color=['#287d8e','#a68bd4','#df9c41','#6c9f63'][:len(d)])
            ax.bar_label(bars,fmt='%.3f',padding=3);ax.axhline(0,color='gray',lw=.8)
            ax.set_title(target);ax.set_ylabel('R² externo · real + sintético');ax.tick_params(axis='x',rotation=15)
        fig.suptitle(f'GANs pareadas · R5 · {frozen["epochs"]} épocas · 24 parcelas · três sementes')
        for ext in ('png','pdf','svg'):fig.savefig(out/f'comparison.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    (out/'RELATORIO.md').write_text('\n'.join(lines)+'\n')


def update_notebook(out):
    import nbformat as nb
    path=ROOT/'Notebook_GANs.ipynb'
    book=nb.read(path,as_version=4)
    if not book.metadata.get('modern_gan_ablation'):
        backup=ROOT/'artifacts/archive/notebooks'/f'Notebook_GANs_antes_modern_gans_{sha(path)[:12]}.ipynb'
        backup.parent.mkdir(parents=True,exist_ok=True)
        if not backup.exists():shutil.copy2(path,backup)
    book.cells=[c for c in book.cells if not c.id.startswith('modern-gan-')]
    heading=nb.v4.new_markdown_cell(
        '## Ablação de GANs modernas — execução independente\n\n'
        'Pix2Pix versus AnyIR-GAN e, se viável, MambaIRv2-GAN. Todos os braços são adversariais. '
        'A tabela aparece somente depois da avaliação completa, com épocas iguais e três sementes. '
        'O pacote corrigido anterior permanece preservado. Esta célula apenas consulta arquivos; não inicia treino.',
        id='modern-gan-heading')
    code="""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown, Image
MODERN_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'pyproject.toml').is_file())
MODERN_RUN = MODERN_ROOT / 'artifacts/runs/2324_modern_gan_ablation_6h'
MODERN_STATUS = json.loads((MODERN_RUN / 'status.json').read_text())
display(pd.DataFrame([MODERN_STATUS]))
if (MODERN_RUN / 'preflight.json').exists():
    display(pd.DataFrame(json.loads((MODERN_RUN / 'preflight.json').read_text())['results']).T)
if MODERN_STATUS['phase'] == 'complete':
    display(pd.read_csv(MODERN_RUN / 'summary.csv'))
    display(pd.read_csv(MODERN_RUN / 'contrasts.csv'))
    display(Image(filename=str(MODERN_RUN / 'comparison.png')))
display(Markdown((MODERN_RUN / 'RELATORIO.md').read_text()))
"""
    cell=nb.v4.new_code_cell(code,id='modern-gan-status')
    # Persist visible status immediately; the code refreshes it on subsequent runs.
    current=json.loads((out/'status.json').read_text())
    cell.outputs=[nb.v4.new_output('display_data',data={'text/plain':json.dumps(current,indent=2)},metadata={})]
    position=next((i for i,c in enumerate(book.cells) if c.id=='c131-history-description'),len(book.cells))
    book.cells[position:position]=[heading,cell]
    book.metadata['modern_gan_ablation']={'run_id':out.name,'read_only_by_default':True}
    nb.validate(book)
    temporary=path.with_suffix('.modern.tmp')
    nb.write(book,temporary);temporary.replace(path)


def run(out, *, recipe=None):
    global STOP_REQUESTED
    def stop(*_):
        global STOP_REQUESTED
        STOP_REQUESTED=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.backends.cudnn.enabled=False
    recs=load_records()
    inputs={str(p.relative_to(ROOT)):sha(p) for r in recs for p in (*r.history_paths,r.target_path)}
    table=ROOT/'data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx'
    source=json.loads((Path(__file__).parent/'_vendor/modern_gans/UPSTREAM.json').read_text())
    import importlib.metadata
    versions={name:importlib.metadata.version(name) for name in
              ('torch','numpy','pandas','scikit-learn','einops','timm')}
    implementation={str(p.relative_to(ROOT)):sha(p) for p in (
        Path(__file__),
        Path(__file__).parent/'modern_gans.py',Path(__file__).parent/'parcel131_correction.py',
        Path(strict.original.__file__),Path(strict.__file__),
        Path(__file__).parent/'_vendor/modern_gans/mambairv2.py')}
    for name,info in source.items():
        original=Path(__file__).parent/f'_vendor/modern_gans/{name}_upstream.py'
        if sha(original)!=info['sha256']:raise ValueError(f'Upstream source changed: {name}')
    core={'schema':1,'inputs':inputs,'table_sha256':sha(table),'configs':CONFIGS,'policy':POLICY,
          'seeds':list(SEEDS),'targets':list(TARGETS),'scenarios':list(SCENARIOS),'upstream':source,
          'loss':'vanilla + 100 L1','batch_size':4,'crop_size':256,'load_size':286,
          'precision':'float32','adversarial_only':True,'max_seconds':21600,
          'implementation_sha256':implementation,'versions':versions,'cuda':torch.version.cuda}
    if recipe:
        core.update(recipe)
    core['fingerprint']=hashlib.sha256(json.dumps(core,sort_keys=True).encode()).hexdigest()
    manifest=out/'protocol.json'
    if manifest.exists():
        protocol=json.loads(manifest.read_text())
        if protocol['fingerprint']!=core['fingerprint']:raise ValueError('Output belongs to another experiment')
        if (out/'completion.json').exists() and json.loads((out/'completion.json').read_text()).get('complete'):
            print('Already complete',out);return
    else:
        protocol={**core,'started_utc':utc(),'started_unix':time.time(),
                  'deadline_unix':None if core.get('runtime_unlimited') else time.time()+21600}
        write(manifest,protocol)
    try:
        check_deadline(protocol['deadline_unix'])
        status(out,'preflight',deadline_unix=protocol['deadline_unix'])
        frozen=json.loads((out/'preflight.json').read_text()) if (out/'preflight.json').exists() else preflight(out,protocol)
        if frozen['epochs']==2000 and protocol.get('reuse_historical', True):validate_historical_control(protocol)
        report(out,False);update_notebook(out)
        real,names=real_features(recs,out)
        for architecture in frozen['architectures']:
            for seed in SEEDS:
                for blocks in subsets():
                    feature_unit(recs,real,names,architecture,blocks,seed,frozen,protocol,out)
        status(out,'evaluating');evaluate(recs,out,protocol,frozen)
        report(out,True)
        # Full cache audit against the scoped real vectors, for every architecture.
        for path in (out/'models').glob('*/*.npz'):
            with np.load(path) as z:
                for fid in z['fids']:
                    np.testing.assert_array_equal(z[f'{fid}_T'],real[int(fid)]['T'])
        status(out,'complete',epochs=frozen['epochs'],architectures=frozen['architectures'],finished_utc=utc())
        write(out/'completion.json',{'complete':True,'architectures':frozen['architectures'],
                                   'epochs':frozen['epochs'],'all_24_parcels':True,'finished_utc':utc()})
        update_notebook(out)
    except BudgetExpired as error:
        status(out,'incomplete_budget',reason=str(error));report(out,False);update_notebook(out)
    except Exception as error:
        import traceback
        (out/'failure.txt').write_text(traceback.format_exc())
        status(out,'failed',reason=repr(error));report(out,False);update_notebook(out)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','benchmark'))
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--architecture',choices=ARCHITECTURES)
    args=parser.parse_args()
    if args.command=='benchmark':benchmark(args.architecture,args.out)
    else:run(args.out.resolve())


if __name__=='__main__':main()
