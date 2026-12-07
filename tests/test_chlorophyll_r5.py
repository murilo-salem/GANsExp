from pathlib import Path
import importlib.util
import json
import numpy as np
import pytest
from milho_experiment.temporal import TemporalRecord

spec = importlib.util.spec_from_file_location('chlorophyll_runner', Path(__file__).parents[1]/'scripts/run_chlorophyll_r5.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def record(fid, block, chl=float('nan')):
    return TemporalRecord(fid, block, 0, ('R2',), 'R5', (Path('r2'),), Path('r5'), 10., 20., chlorophyll=chl)


def test_target_preserves_missing_chlorophyll():
    assert record(1, 1, 33.).target('CHL_total') == 33.
    assert np.isnan(record(2, 2).target('clorofila'))
    assert record(1, 1, 33.).target('Biomassa') == 10.


def test_cache_allows_unlabelled_training_but_rejects_held_block(tmp_path):
    labelled, unlabelled, held = record(1,1,33.),record(2,1),record(3,2,34.)
    prefix=tmp_path/'blocks1_s7_e2000'
    meta=dict(train_fids=[1,2],train_blocks=[1])
    prefix.with_suffix('.json').write_text(json.dumps(meta))
    np.savez(prefix.with_suffix('.npz'),fids=[3], **{f'3_{k}':np.array([1.]) for k in ('H','T','S')})
    provider=runner.CachedFeatures([labelled,unlabelled,held],tmp_path,7)
    assert 3 in provider.evaluation([labelled],[held])
    assert provider.audit[-1]['gan_train_fids']==[1,2]
    meta['train_fids']=[1,3]
    prefix.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(AssertionError):provider.evaluation([labelled],[held])


def test_cire_correction_excludes_zero_denominator_only(tmp_path, monkeypatch):
    image=np.zeros((16,16,3),dtype=np.float32)
    image[:]=[.1,.2,.6]
    image[0,0]=[.1,0.,.6]
    monkeypatch.setattr(runner,'load_record',lambda r:((image.copy(),),image.copy()))
    overrides=runner.valid_real_cire([record(1,1,33.)],tmp_path)
    assert len(overrides)==2
    np.testing.assert_allclose(overrides[(1,'T',0)],2.,rtol=1e-6)
    mask=np.load(tmp_path/'excluded_1_T_0.npy')
    assert mask.sum()==1 and mask[0,0]
    assert all(key[1]!='S' for key in overrides)


def test_fresh_real_policy_covers_parcel_130():
    from milho_experiment.season_cire import corrected_vector
    image=np.full((16,16,3),.2,dtype=np.float32)
    image[...,0]=.1;image[...,2]=.6;image[0,0,1]=0
    original=np.arange(43,dtype=float)
    corrected=corrected_vector(original,image,fid=130,stage='R5',policy='valid_real_r5_cire')
    np.testing.assert_allclose(corrected[0],2.,rtol=1e-6)
    np.testing.assert_array_equal(corrected[1:],original[1:])
    np.testing.assert_array_equal(corrected_vector(original,image,fid=130,stage='R2',policy='valid_real_r5_cire'),original)


def test_chlorophyll_variant_never_reuses_other_target_weights(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    import run_pix2pix_ablation as pix
    args=SimpleNamespace(out=tmp_path,targets=['CHL_total'],season='2223',stage4=tmp_path,table=tmp_path/'field.xlsx',
        n_jobs=1,device='cpu',reference_biomass=tmp_path,reference_productivity=tmp_path,reference_chlorophyll=tmp_path)
    calls=[]
    monkeypatch.setattr(pix.strict,'run',lambda parsed:calls.append(parsed))
    pix.run_variant(args,'robust')
    assert len(calls)==1 and calls[0].target=='CHL_total'
    assert calls[0].reuse_gan_run is None
    assert calls[0].strict_only and calls[0].epochs==2000 and calls[0].seeds==[7,11,23]


def test_chlorophyll_assembly_accepts_23_units(tmp_path):
    import sys
    from types import SimpleNamespace
    import pandas as pd
    sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
    import run_pix2pix_ablation as pix
    baseline=tmp_path/'baseline';baseline.mkdir()
    variant=tmp_path/'variants/robust/chl_total';variant.mkdir(parents=True)
    blocks={str(i):i//6+1 for i in range(23)}
    (baseline/'experiment.json').write_text(json.dumps(dict(labelled_blocks=blocks)))
    rows=[]
    for outer in range(1,5):
        for seed in (7,11,23):
            for dest,score in ((baseline,.8),(variant,.7)):
                (dest/f'selection_strict_augment_hybrid_o{outer}_s{seed}.json').write_text(json.dumps(dict(inner_r2=score)))
            for fid,block in blocks.items():
                if block==outer:
                    for scenario in pix.strict.SCENARIOS:rows.append(dict(arm='strict',outer_block=block,seed=seed,fid=int(fid),scenario=scenario,y=float(fid),prediction=float(fid)+.1))
    pd.DataFrame(rows).to_csv(baseline/'oof_predictions.csv',index=False)
    args=SimpleNamespace(out=tmp_path/'variants',targets=['CHL_total'],season='2223',baseline_chlorophyll=baseline)
    pix.assemble(args,'robust')
    selected=pd.read_csv(args.out/'oof_selected_robust.csv')
    assert len(selected)==207 and set(selected.chosen_variant)=={'baseline'}
