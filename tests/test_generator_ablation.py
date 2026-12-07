import json
from types import SimpleNamespace

import pytest
import torch

from milho_experiment import generator_ablation as queue
from milho_experiment import modern_gan_ablation as runtime
from milho_experiment.modern_gans import make_generator


@pytest.mark.parametrize('architecture,config', [
    ('resnet6_gan', {'width': 8}),
    ('restormer_gan', {'dim': 8, 'num_blocks': [1, 1, 1, 1], 'num_refinement_blocks': 1}),
])
def test_temporal_adapters_preserve_shape_range_and_gradients(architecture, config):
    torch.set_num_threads(1)
    model = make_generator(architecture, config=config)
    source = torch.randn(2, 12, 32, 32, requires_grad=True)
    output = model(source)
    assert output.shape == (2, 3, 32, 32)
    assert torch.isfinite(output).all() and output.abs().max() <= 1
    output.square().mean().backward()
    assert torch.isfinite(source.grad).all()
    assert source.grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA selective scan')
def test_mamba_cuda_scan_matches_reference_forward_and_backward():
    scan = pytest.importorskip('mamba_ssm.ops.selective_scan_interface')
    torch.manual_seed(7)
    values = [torch.randn(2, 8, 32, device='cuda'),
              torch.rand(2, 8, 32, device='cuda'),
              -torch.rand(8, 4, device='cuda'),
              torch.randn(2, 1, 4, 32, device='cuda'),
              torch.randn(2, 1, 4, 32, device='cuda')]
    native_inputs = [v.detach().clone().requires_grad_() for v in values]
    reference_inputs = [v.detach().clone().requires_grad_() for v in values]
    native = scan.selective_scan_fn(*native_inputs, delta_softplus=True)
    reference = scan.selective_scan_ref(*reference_inputs, delta_softplus=True)
    torch.testing.assert_close(native, reference, rtol=2e-4, atol=2e-4)
    native.square().mean().backward()
    reference.square().mean().backward()
    for actual, expected in zip(native_inputs, reference_inputs):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=5e-4, atol=5e-4)


def fake_benchmark(argv, **kwargs):
    architecture = argv[argv.index('--architecture') + 1]
    output = argv[argv.index('--out') + 1]
    runtime.write(output, {'available': True, 'seconds_per_step': .1})
    return SimpleNamespace(returncode=0)


def test_four_branches_have_fixed_epochs_and_no_deadline(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.subprocess, 'run', fake_benchmark)
    frozen = runtime.preflight(tmp_path, {'architectures': queue.ARCHITECTURES, 'fixed_epochs': 2000})
    assert frozen['architectures'] == list(queue.ARCHITECTURES)
    assert frozen['epochs'] == 2000
    assert frozen['training_deadline_unix'] is None
    assert not frozen['selection_uses_external_performance']
    runtime.check_deadline(None)


def test_failed_mamba_blocks_entire_queue(tmp_path, monkeypatch):
    def process(argv, **kwargs):
        if argv[argv.index('--architecture') + 1] == 'mambairv2_gan':
            return SimpleNamespace(returncode=1)
        return fake_benchmark(argv, **kwargs)
    monkeypatch.setattr(runtime.subprocess, 'run', process)
    with pytest.raises(RuntimeError, match='All requested generators'):
        runtime.preflight(tmp_path, {'architectures': queue.ARCHITECTURES, 'fixed_epochs': 2000})
    assert not (tmp_path / 'preflight.json').exists()
    assert not json.loads((tmp_path / 'preflight_failed.json').read_text())['mambairv2_gan']['available']


def test_queue_waits_for_gpu_instead_of_starting_training(tmp_path, monkeypatch):
    busy = iter([[{'pid': 123, 'memory_mib': '1200'}], []])
    sleeps = []
    monkeypatch.setattr(queue, 'external_gpu_processes', lambda: next(busy))
    monkeypatch.setattr(queue.time, 'sleep', sleeps.append)
    queue.wait_for_gpu(tmp_path)
    assert sleeps == [30]
    assert json.loads((tmp_path / 'status.json').read_text())['phase'] == 'waiting_gpu'


def test_new_notebook_section_preserves_existing_content(tmp_path, monkeypatch):
    import nbformat as nb
    notebook = nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell('Historical results', id='modern-gan-heading')])
    nb.write(notebook, tmp_path / 'Notebook_GANs.ipynb')
    out = tmp_path / 'artifacts/runs/new'
    runtime.write(out / 'status.json', {'phase': 'preflight'})
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    queue.update_notebook(out)
    queue.update_notebook(out)
    book = nb.read(tmp_path / 'Notebook_GANs.ipynb', as_version=4)
    assert book.cells[0].source == 'Historical results'
    assert len(book.cells) == 3
    assert 'artifacts/runs/new' in book.cells[-1].source
