"""Exploratory CIrededge validity reanalysis; fixed GANs, nested regression refit."""
from pathlib import Path
import json
import importlib.util
import numpy as np
import pandas as pd
import torch
from milho_experiment import modern_gan_ablation as m

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'artifacts/runs/2324_pix2pix_250_repro_20261123'
OUT = ROOT / 'artifacts/runs/2324_pix2pix_250_valid_cire_20261123'
spec = importlib.util.spec_from_file_location('valid_cire', ROOT / 'scripts/reavaliar_produtividade_pixels_validos.py')
valid_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(valid_module)


class CorrectedFeatures(m.ReadOnlyFeatures):
    def evaluation(self, train, validation):
        original = super().evaluation(train, validation)
        blocks = tuple(sorted({r.block for r in train}))
        key = 'blocks' + '-'.join(map(str, blocks)) + f'_s{self.seed}_e250'
        prefix = OUT / 'features' / key
        if not prefix.with_suffix('.npz').exists():
            excluded = [r for r in self.records if r.block not in blocks]
            checkpoint = self.out / 'models/pix2pix_unet' / (key + '.pth')
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            assert state['completed_epochs'] == 250
            assert state['identity']['train_fids'] == sorted(r.fid for r in train)
            generator = m.make_generator('pix2pix_unet').cuda()
            generator.load_state_dict(state['state_dict'])
            generator.eval()
            del state
            fake = m.strict.original.generate(generator, excluded, (), torch.device('cuda'))
            del generator
            torch.cuda.empty_cache()
            bundle = self.memory[key]
            arrays, audit = {}, []
            for r in excluded:
                history, target = m.load_record(r)
                for kind, images in [('H', history), ('T', [target]), ('S', [fake[r.fid]])]:
                    values = bundle[r.fid][kind].copy()
                    for index, image in enumerate(images):
                        offset = index * 43  # CIrededge is first in the persisted feature order.
                        value, invalid = valid_module.valid_cire(image)
                        old = float(values[offset])
                        if kind == 'S':
                            np.testing.assert_allclose(m.parcel_features(image)['CIrededge'], old, rtol=2e-4, atol=2e-5)
                        if invalid:
                            values[offset] = value
                        audit.append(dict(fid=r.fid, kind=kind, stage_index=index,
                                          invalid_pixels=invalid, old_cire=old, new_cire=float(values[offset])))
                    arrays[f'{r.fid}_{kind}'] = values
            prefix.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(prefix.with_suffix('.npz'), **arrays)
            pd.DataFrame(audit).to_csv(prefix.with_suffix('.audit.csv'), index=False)
            m.write(prefix.with_suffix('.provenance.json'), {'source_checkpoint': str(checkpoint),
                    'sha256': m.sha(checkpoint), 'gan_retrained': False})
        with np.load(prefix.with_suffix('.npz')) as z:
            return {r.fid: {kind: z[f'{r.fid}_{kind}'].copy() for kind in ('H','T','S')} for r in validation}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.enabled = False
    recs = m.load_records()
    names = json.loads((SOURCE / 'feature_names.json').read_text())
    assert len(names) == 43 and names[0] == 'CIrededge'
    m.write(OUT / 'protocol.json', {'source': str(SOURCE), 'rule': 'Original NDVI mask; finite NIR and CIrededge, finite RedEdge > 0',
        'targets': list(m.TARGETS), 'seeds': list(m.SEEDS), 'epochs': 250, 'gan_weights_fixed': True,
        'regression_selection': 'Full original grid, strict nested block CV, repeated',
        'interpretation': 'Exploratory reanalysis after inspecting external errors; 24 parcels retained'})
    protocol = json.loads((SOURCE / 'protocol.json').read_text())
    path = OUT / 'oof_predictions.csv'
    rows = pd.read_csv(path).to_dict('records') if path.exists() else []
    for seed in m.SEEDS:
        features = CorrectedFeatures(recs, SOURCE, 'pix2pix_unet', seed, 250, protocol)
        for target in m.TARGETS:
            for outer in (1,2,3,4):
                train = [r for r in recs if r.block != outer]
                test = [r for r in recs if r.block == outer]
                for scenario in m.SCENARIOS:
                    if any(r['seed']==seed and r['target']==target and r['outer_block']==outer and r['scenario']==scenario for r in rows):
                        continue
                    x,y,_,xt = m.strict.original.scenario_matrices(scenario, train, test,
                        features.crossfit(train), features.evaluation(train,test), target, False)
                    audit=[]
                    folds=m.strict.strict_folds(train,features,scenario,target,audit)
                    fitted,details=m.strict.select_regression(x,y,folds,seed=seed+outer,n_jobs=4)
                    m.write(OUT/'regression'/target/f'{scenario}_o{outer}_s{seed}.json',details)
                    m.write(OUT/'isolation'/target/f'{scenario}_o{outer}_s{seed}.json',audit)
                    for r,pred in zip(test,np.asarray(fitted.predict(xt)).ravel()):
                        rows.append(dict(seed=seed,target=target,outer_block=outer,scenario=scenario,fid=r.fid,y=r.target(target),prediction=float(pred)))
                    pd.DataFrame(rows).to_csv(path,index=False)
                    m.status(OUT,'evaluating',seed=seed,target=target,outer_block=outer,scenario=scenario)
    frame=pd.DataFrame(rows)
    assert len(frame)==432 and not frame.duplicated(['seed','target','fid','scenario']).any()
    ensemble=frame.groupby(['target','scenario','fid','outer_block','y'],as_index=False).prediction.mean()
    ensemble.to_csv(OUT/'oof_ensemble.csv',index=False)
    pd.DataFrame([dict(target=t,scenario=s,n=len(d),**m.strict.metrics(d)) for (t,s),d in ensemble.groupby(['target','scenario'])]).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame([dict(target=t,scenario=s,seed=seed,**m.strict.metrics(d)) for (t,s,seed),d in frame.groupby(['target','scenario','seed'])]).to_csv(OUT/'metrics_per_seed.csv',index=False)
    m.write(OUT/'completion.json',{'complete':True,'n_predictions':432,'all_24_parcels':True,'gan_retrained':False})
    m.status(OUT,'complete')
    print(pd.read_csv(OUT/'summary.csv').to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
