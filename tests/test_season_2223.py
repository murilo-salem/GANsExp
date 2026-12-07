from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from milho_experiment.temporal import TemporalRecord, build_season_records, crop_records
from milho_experiment.pipeline.stage_08_scenarios import stage12_temporal_gan_value as image
from milho_experiment.pipeline.stage_08_scenarios import strict_gan_regression as strict
from milho_experiment.season_cire import corrected_cire_2223, corrected_vector, cire_position


def dataset(tmp_path):
    stage4=tmp_path/'stage4';stage4.mkdir()
    manifest=[];field=[]
    for block in range(1,5):
        for dose in range(6):
            for stage in ('V8','V11','V18','R2','R5'):
                field.append(dict(Estagio=stage,Bloco=block,Dose_N=dose,
                                  Biomassa=block*100+dose+(1000 if stage=='R5' else 0),
                                  Produtividade=2000+block*10+dose))
                for replicate in (0,1):
                    fid=(block-1)*12+dose*2+replicate+1
                    filename=f'{stage}_{fid}.npy'
                    np.save(stage4/filename,np.full((8,8,3),.1+.01*replicate,np.float32))
                    manifest.append(dict(fid=fid,stage=stage,bloco=block,dose_n=dose,npy=filename))
    pd.DataFrame(manifest).to_csv(stage4/'manifest.csv',index=False)
    table=tmp_path/'field.xlsx';pd.DataFrame(field).to_excel(table,index=False)
    return stage4,table


def test_2223_uses_24_units_without_losing_48_crops(tmp_path):
    stage4,table=dataset(tmp_path)
    units=build_season_records(stage4,table,season='2223')
    assert len(units)==24 and len(crop_records(units))==48
    assert len({r.fid for r in crop_records(units)})==48
    assert all(r.history_stages==('V8','V11','V18','R2') for r in units)
    assert all(r.biomass>=1100 and len(r.members)==2 for r in units)
    assert pd.Series([r.block for r in units]).value_counts().to_dict()=={1:6,2:6,3:6,4:6}
    for held in range(1,5):
        train={m.fid for r in units if r.block!=held for m in crop_records([r])}
        test={m.fid for r in units if r.block==held for m in crop_records([r])}
        assert not train.intersection(test) and len(train)==36 and len(test)==12


def test_incomplete_crop_pair_cannot_silently_change_sample_size(tmp_path):
    stage4,table=dataset(tmp_path)
    manifest=pd.read_csv(stage4/'manifest.csv')
    manifest[~((manifest.fid==1)&(manifest.stage=='R5'))].to_csv(stage4/'manifest.csv',index=False)
    with pytest.raises(ValueError,match='dois recortes'):
        build_season_records(stage4,table,season='2223')


def unit():
    a=TemporalRecord(1,1,0,('V8','V11','V18','R2'),'R5',(),Path('a'),100,200)
    b=replace(a,fid=2)
    return replace(a,members=(a,b))


def test_attributes_are_extracted_per_crop_before_aggregation(monkeypatch):
    r=unit()
    def load(member):
        a=np.full((8,8,3),1 if member.fid==1 else 3,np.float32)
        return (a,a,a,a),a
    monkeypatch.setattr(image,'load_record',load)
    monkeypatch.setattr(image,'_feature_vector',lambda a:np.array([float(a[0,0,0])**2]))
    bundle=image.feature_bundle([r],{1:np.full((8,8,3),2),2:np.full((8,8,3),4)})
    np.testing.assert_array_equal(bundle[1]['T'],[5])
    np.testing.assert_array_equal(bundle[1]['S'],[10])
    np.testing.assert_array_equal(bundle[1]['H'],[5]*4)
    matrix,y,groups,_=image.scenario_matrices('augment_hybrid',[r],[r],bundle,bundle,'Biomassa',False)
    assert matrix.shape==(2,1)
    np.testing.assert_array_equal(y,[100,100])
    np.testing.assert_array_equal(groups,[1,1])


def test_generate_keeps_both_crop_predictions(monkeypatch):
    r=unit()
    a=np.full((8,8,3),.25,np.float32)
    monkeypatch.setattr(image,'load_record',lambda _:((a,a,a,a),a))
    class FirstBands(nn.Module):
        def forward(self,x):return x[:,:3]
    fakes=image.generate(FirstBands(),[r],(),torch.device('cpu'))
    assert set(fakes)=={1,2}
    np.testing.assert_allclose(fakes[1],a)


def test_gan_training_records_both_crop_identities(tmp_path,monkeypatch):
    import models.networks
    seen=[]
    class Dataset(torch.utils.data.Dataset):
        def __len__(self):return 2
        def __getitem__(self,i):return torch.full((12,8,8),.1),torch.full((3,8,8),.2)
    def data(records,*args):
        seen.extend(r.fid for r in records)
        return SimpleNamespace(dataset=Dataset())
    monkeypatch.setattr(image,'_TemporalTorchDataset',data)
    monkeypatch.setattr(image,'_new_generator',lambda *_:nn.Sequential(nn.Conv2d(12,3,1),nn.Tanh()))
    monkeypatch.setattr(models.networks,'define_D',lambda *_args,**_kwargs:nn.Conv2d(15,1,1))
    checkpoint=tmp_path/'small.pth'
    image.train_gan([unit()],(),epochs=1,seed=7,batch_size=4,device=torch.device('cpu'),checkpoint=checkpoint)
    assert seen==[1,2]
    assert torch.load(checkpoint,weights_only=True)['train_fids']==[1,2]


def test_strict_only_reporting_does_not_read_2324_history(tmp_path,monkeypatch):
    (tmp_path/'experiment.json').write_text(json.dumps({'target':'Biomassa','strict_only':True}))
    rows=[dict(arm='strict',scenario=s,seed=7,fid=fid,outer_block=(fid-1)//6+1,
               y=float(fid),prediction=float(fid)+error)
          for s,error in [('augment_real',2),('augment_synthetic',3),('augment_hybrid',1)]
          for fid in range(1,25)]
    pd.DataFrame(rows).to_csv(tmp_path/'oof_predictions.csv',index=False)
    monkeypatch.setattr(strict,'paired_stratified_bootstrap_delta',lambda *_:(.01,.2))
    summary,contrast=strict.report(tmp_path,tmp_path/'missing_history')
    assert set(summary.arm)=={'strict'} and set(summary.n)=={24}
    assert len(summary)==3 and contrast.iloc[0].delta_r2>0


def test_2223_cire_rule_changes_only_audited_real_r5_attribute():
    from milho_experiment.indices import rrenir_indices
    a=np.tile(np.array([.1,.3,.7],np.float32),(16,16,1))
    a[0,0,1]=0
    before=a.copy()
    raw=float(rrenir_indices(a)['CIrededge'].mean())
    corrected,mask=corrected_cire_2223(a,fid=2,original=raw)
    assert mask.sum()==1 and corrected<2 and raw>100
    for kwargs in [dict(fid=131),dict(fid=2,stage='R2'),dict(fid=2,kind='S')]:
        value,excluded=corrected_cire_2223(a,original=raw,**kwargs)
        assert value==raw and not excluded.any()
    vector=np.arange(32,dtype=float);vector[cire_position()]=raw
    repaired=corrected_vector(vector,a,fid=2,stage='R5',policy='2223_real_r5_cire')
    changed=np.flatnonzero(vector!=repaired)
    np.testing.assert_array_equal(changed,[cire_position()])
    np.testing.assert_array_equal(a,before)
