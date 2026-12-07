import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from milho_experiment import modern_gan_ablation as run
from milho_experiment.modern_gans import adversarial_step, make_generator


def test_epoch_budget_accounts_for_matched_control_training():
    times={'pix2pix_unet':.05,'anyir_gan':.05}
    assert run.choose_epochs(times,20_000,reuse_control=True)[0]==2000
    assert run.choose_epochs(times,20_000,reuse_control=False)[0]==1000
    with pytest.raises(ValueError,match='250 matched epochs'):
        run.choose_epochs(times,1)


def test_subsets_are_complete_and_budget_iteration_count_is_exact():
    groups=run.subsets()
    assert len(groups)==14 and len(set(groups))==14
    assert sum(int(np.ceil(len(g)*6/4)) for g in groups)==46
    assert all(0<len(g)<4 for g in groups)


def test_expired_deadline_does_not_continue():
    with pytest.raises(run.BudgetExpired):run.check_deadline(time.time()-1)


def test_preflight_excludes_unavailable_mamba_before_freezing_budget(tmp_path,monkeypatch):
    def benchmark_process(argv,**kwargs):
        assert argv[2]=='milho_experiment.modern_gan_ablation'
        architecture=argv[argv.index('--architecture')+1]
        path=argv[argv.index('--out')+1]
        if architecture=='mambairv2_gan':return SimpleNamespace(returncode=1)
        run.write(path,dict(architecture=architecture,available=True,seconds_per_step=.01))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(run.subprocess,'run',benchmark_process)
    frozen=run.preflight(tmp_path,{'deadline_unix':time.time()+21600})
    assert frozen['architectures']==['pix2pix_unet','anyir_gan']
    assert not frozen['results']['mambairv2_gan']['available']
    assert frozen['epochs']==2000
    assert frozen['selection_uses_external_performance'] is False


@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_adversarial_step_updates_both_networks_with_finite_gradients(device):
    torch.manual_seed(7)
    g=nn.Sequential(nn.Conv2d(12,3,1),nn.Tanh()).to(device)
    d=nn.Conv2d(15,1,1).to(device)
    og=torch.optim.Adam(g.parameters(),lr=.001);od=torch.optim.Adam(d.parameters(),lr=.001)
    before_g=[p.detach().clone() for p in g.parameters()]
    before_d=[p.detach().clone() for p in d.parameters()]
    metrics=adversarial_step(g,d,torch.rand(2,12,8,8,device=device),
                            torch.rand(2,3,8,8,device=device),og,od,check_gradients=True)
    assert np.isfinite(list(metrics.values())).all()
    assert any(not torch.equal(a,b) for a,b in zip(before_g,g.parameters()))
    assert any(not torch.equal(a,b) for a,b in zip(before_d,d.parameters()))
    assert all(torch.isfinite(p.grad).all() for p in [*g.parameters(),*d.parameters()])


def test_anyir_adapter_accepts_temporal_channels_and_has_bounded_output():
    pytest.importorskip('timm');pytest.importorskip('einops');pytest.importorskip('fvcore')
    torch.set_num_threads(1)
    model=make_generator('anyir_gan',config={'dim':8,'num_blocks':[1,1,1,1],'num_refinement_blocks':1})
    x=torch.rand(2,12,16,16,requires_grad=True)
    out=model(x)
    assert out.shape==(2,3,16,16)
    assert torch.isfinite(out).all() and out.min()>=-1 and out.max()<=1
    out.mean().backward()
    assert torch.isfinite(x.grad).all()


def test_architecture_validation():
    with pytest.raises(ValueError):make_generator('not-a-generator')
    with pytest.raises(ValueError):make_generator('anyir_gan',input_channels=3)


def test_read_only_features_rejects_overlap_and_cache_identity_mismatch(tmp_path):
    records=[SimpleNamespace(fid=1,block=1),SimpleNamespace(fid=2,block=2)]
    protocol={'fingerprint':'abc'}
    reader=run.ReadOnlyFeatures(records,tmp_path,'anyir_gan',7,250,protocol)
    with pytest.raises(AssertionError):reader.evaluation([records[0]],[records[0]])
    prefix=tmp_path/'models/anyir_gan/blocks1_s7_e250'
    prefix.parent.mkdir(parents=True)
    spec=run.identity('pix2pix_unet',(1,),7,250,protocol)
    spec['train_fids']=[1]
    prefix.with_suffix('.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='provenance mismatch'):
        reader.evaluation([records[0]],[records[1]])


def test_completed_feature_unit_produces_external_diagnostics_and_readable_cache(tmp_path,monkeypatch):
    records=[SimpleNamespace(fid=i,block=i) for i in range(1,5)]
    image=np.tile(np.array([.1,.4,.6],np.float32),(16,16,1))
    features=run.parcel_features(image);names=sorted(features)
    vector=np.array([features[n] for n in names])
    real={r.fid:{'T':vector.copy(),'H':np.tile(vector,4)} for r in records}
    monkeypatch.setattr(run,'train_unit',lambda *_args,**_kwargs:nn.Identity())
    monkeypatch.setattr(run.strict.original,'generate',lambda _g,recs,*_args,**_kwargs:
                        {r.fid:image.copy() for r in recs})
    monkeypatch.setattr(run,'load_record',lambda _:((image,)*4,image))
    frozen={'epochs':250,'training_deadline_unix':time.time()+60}
    protocol={'fingerprint':'integration','deadline_unix':time.time()+60}
    run.feature_unit(records,real,names,'anyir_gan',(1,2,3),7,frozen,protocol,tmp_path)
    prefix=tmp_path/'models/anyir_gan/blocks1-2-3_s7_e250'
    metrics=run.pd.read_csv(prefix.with_suffix('.image.csv'))
    assert metrics.fid.tolist()==[4]
    np.testing.assert_allclose(metrics.spectral_mae,0,atol=1e-7)
    # The existing SSIM uses float32 moment products; constant-image variance
    # cancellation introduces ~1e-5 roundoff even for identical inputs.
    np.testing.assert_allclose(metrics.ssim,1,atol=2e-5)
    assert len(run.pd.read_csv(prefix.with_suffix('.attributes.csv')))==len(names)
    reader=run.ReadOnlyFeatures(records,tmp_path,'anyir_gan',7,250,protocol)
    result=reader.evaluation(records[:3],records[3:])
    np.testing.assert_array_equal(result[4]['T'],vector)
    np.testing.assert_array_equal(result[4]['S'],vector)


def test_resume_reproduces_uninterrupted_training(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    import models.networks
    monkeypatch.setattr(run,'make_generator',lambda *_:nn.Sequential(nn.Conv2d(12,3,1),nn.Tanh()))
    monkeypatch.setattr(models.networks,'define_D',lambda *_args,**_kwargs:nn.Conv2d(15,1,1))
    class SmallDataset(torch.utils.data.Dataset):
        def __init__(self,seed):self.generator=torch.Generator().manual_seed(seed)
        def __len__(self):return 6
        def __getitem__(self,i):
            v=torch.rand((),generator=self.generator)
            return torch.full((12,8,8),i/10)*v,torch.full((3,8,8),i/20)*v
    monkeypatch.setattr(run.strict.original,'_TemporalTorchDataset',
                        lambda *_args,**_kwargs:SimpleNamespace(dataset=SmallDataset(7)))
    spec={'seed':7,'epochs':4}
    uninterrupted=run.train_unit([], 'anyir_gan',spec,tmp_path/'full.pth',time.time()+60,lambda *_:None,device='cpu')
    original_deadline=run.check_deadline
    calls=[0]
    def interrupt(_):
        calls[0]+=1
        if calls[0]==3:raise run.BudgetExpired('test interruption')
    monkeypatch.setattr(run,'check_deadline',interrupt)
    with pytest.raises(run.BudgetExpired):
        run.train_unit([], 'anyir_gan',spec,tmp_path/'resumed.pth',time.time()+60,lambda *_:None,device='cpu')
    saved=torch.load(tmp_path/'resumed.pth',weights_only=True)
    assert saved['completed_epochs']==2
    monkeypatch.setattr(run,'check_deadline',original_deadline)
    resumed=run.train_unit([], 'anyir_gan',spec,tmp_path/'resumed.pth',time.time()+60,lambda *_:None,device='cpu')
    for a,b in zip(uninterrupted.parameters(),resumed.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
