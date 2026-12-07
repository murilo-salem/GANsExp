"""Fixed, resumable four-generator experiment, separate from historical runs."""
from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')

import numpy as np
import torch

from . import modern_gan_ablation as runtime

ARCHITECTURES = ('pix2pix_unet', 'resnet6_gan', 'restormer_gan', 'mambairv2_gan')
DEFAULT_OUT = runtime.ROOT / 'artifacts/runs/2324_generator_ablation_e2000'


def external_gpu_processes():
    """Ignore desktop graphics and this controller's own worker descendants."""
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                             '--format=csv,noheader,nounits'], check=True,
                            capture_output=True, text=True)
    busy = []
    for row in csv.reader(io.StringIO(result.stdout)):
        if len(row) != 2:
            continue
        pid = int(row[0].strip())
        try:
            command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
            ancestor = pid
            while ancestor > 1 and ancestor != os.getpid():
                stat = Path(f'/proc/{ancestor}/stat').read_text().rsplit(')', 1)[1].split()
                ancestor = int(stat[1])
            if ancestor == os.getpid():
                continue
        except FileNotFoundError:
            continue
        if any(name in command for name in ('chrome --type=gpu-process', 'Xorg', 'gnome-shell')):
            continue
        busy.append({'pid': pid, 'memory_mib': row[1].strip(), 'command': command})
    return busy


def wait_for_gpu(out):
    while busy := external_gpu_processes():
        runtime.status(out, 'waiting_gpu', processes=busy)
        runtime.check_deadline(None)
        time.sleep(30)


def recipe(epochs=2000):
    vendor = Path(__file__).parent / '_vendor/modern_gans'
    upstream = json.loads((vendor / 'RESTORMER_UPSTREAM.json').read_text())
    if runtime.sha(vendor / 'restormer_upstream.py') != upstream['sha256']:
        raise ValueError('Restormer upstream checksum mismatch')
    from .pix2pix import checkout
    files = [Path(__file__), vendor / 'restormer_upstream.py', vendor / 'RESTORMER_UPSTREAM.json',
             checkout() / 'models/networks.py',
             runtime.ROOT / 'scripts/setup_generator_ablation.py',
             DEFAULT_OUT / 'setup/mamba_build_manifest.json']
    import importlib.metadata
    import selective_scan_cuda
    return {'architectures': list(ARCHITECTURES), 'fixed_epochs': epochs,
            'benchmark_timeout': 600, 'reuse_historical': False,
            'runtime_unlimited': True, 'max_seconds': None,
            'cuda_allocator': os.environ['PYTORCH_ALLOC_CONF'],
            'generator_recipe_sha256': {str(p): runtime.sha(p) for p in files},
            'mamba_ssm_version': importlib.metadata.version('mamba-ssm'),
            'selective_scan_binary_sha256': runtime.sha(Path(selective_scan_cuda.__file__)),
            'gpu_name': torch.cuda.get_device_name(),
            'gpu_capability': list(torch.cuda.get_device_capability()),
            'restormer_upstream': upstream, 'execution_order': 'architecture_seed_subset'}


def update_notebook(out):
    import nbformat as nb
    path = runtime.ROOT / 'Notebook_GANs.ipynb'
    book = nb.read(path, as_version=4)
    book.cells = [c for c in book.cells if not c.id.startswith('generator-ablation-')]
    heading = nb.v4.new_markdown_cell(
        '## Ablação de quatro geradores — 2.000 épocas\n\n'
        'Pix2Pix U-Net, ResNet-6, Restormer compacto e MambaIRv2 compacto; '
        'PatchGAN e perdas fixos, sementes 7/11/23 e validação estrita por blocos. '
        'Esta seção consulta os resultados e não inicia treinamentos.', id='generator-ablation-heading')
    relative = str(out.relative_to(runtime.ROOT))
    code = f'''from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown, Image
GENERATOR_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'pyproject.toml').is_file())
GENERATOR_RUN = GENERATOR_ROOT / {relative!r}
GENERATOR_STATUS = json.loads((GENERATOR_RUN / 'status.json').read_text())
display(pd.DataFrame([GENERATOR_STATUS]))
if (GENERATOR_RUN / 'preflight.json').exists():
    display(pd.DataFrame(json.loads((GENERATOR_RUN / 'preflight.json').read_text())['results']).T)
if GENERATOR_STATUS['phase'] == 'complete':
    display(pd.read_csv(GENERATOR_RUN / 'summary.csv'))
    display(pd.read_csv(GENERATOR_RUN / 'contrasts.csv'))
    display(Image(filename=str(GENERATOR_RUN / 'comparison.png')))
if (GENERATOR_RUN / 'RELATORIO.md').exists():
    display(Markdown((GENERATOR_RUN / 'RELATORIO.md').read_text()))
'''
    cell = nb.v4.new_code_cell(code, id='generator-ablation-status')
    current = json.loads((out / 'status.json').read_text())
    cell.outputs = [nb.v4.new_output('display_data', data={'text/plain': json.dumps(current, indent=2)}, metadata={})]
    book.cells.extend([heading, cell])
    book.metadata['generator_ablation'] = {'run_id': out.name, 'read_only_by_default': True}
    nb.validate(book)
    temporary = path.with_suffix('.generator.tmp')
    nb.write(book, temporary)
    temporary.replace(path)


def install_runtime(out):
    original_feature = runtime.feature_unit
    original_report = runtime.report
    original_status = runtime.status

    def status(directory, phase, **values):
        values.pop('deadline_unix', None)
        original_status(directory, phase, **values, runtime_unlimited=True)

    def feature(*args, **kwargs):
        wait_for_gpu(out)
        return original_feature(*args, **kwargs)

    def report(directory, complete):
        original_report(directory, complete)
        path = directory / 'RELATORIO.md'
        text = path.read_text().replace(
            'AnyIR-GAN e MambaIRv2-GAN são adaptações experimentais com PatchGAN, não receitas GAN publicadas pelos autores.',
            'U-Net, ResNet-6, Restormer e MambaIRv2 usam o mesmo PatchGAN. '
            'Restormer-GAN e MambaIRv2-GAN são adaptações experimentais.')
        text = text.replace('O orçamento foi escolhido por tempo medido, antes de consultar os resultados externos.',
                            '2.000 épocas fixadas previamente; sem limite global de horas. Controle retreinado nesta execução.')
        path.write_text(text)

    runtime.status = status
    runtime.feature_unit = feature
    runtime.report = report
    runtime.update_notebook = update_notebook


def smoke(out):
    """Real training, held-out image diagnostics and downstream regression, one epoch."""
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.metrics import mean_absolute_error
    recs = runtime.load_records()
    real, names = runtime.real_features(recs, out)
    frozen = {'epochs': 1, 'training_deadline_unix': None}
    protocol = {'fingerprint': 'smoke-' + runtime.sha(Path(__file__)),
                'deadline_unix': None, 'reuse_historical': False}
    train = [r for r in recs if r.block in (1, 2, 3)]
    test = [r for r in recs if r.block == 4]
    rows = []
    for architecture in ARCHITECTURES:
        wait_for_gpu(out)
        runtime.feature_unit(recs, real, names, architecture, (1, 2, 3), 7, frozen, protocol, out)
        reader = runtime.ReadOnlyFeatures(recs, out, architecture, 7, 1, protocol)
        heldout = reader.evaluation(train, test)
        x = np.array([real[r.fid]['T'] for r in train])
        xt = np.array([heldout[r.fid]['S'] for r in test])
        assert np.isfinite(x).all() and np.isfinite(xt).all()
        for target in runtime.TARGETS:
            regressor = ExtraTreesRegressor(n_estimators=16, random_state=7, n_jobs=4)
            regressor.fit(x, [r.target(target) for r in train])
            pred = regressor.predict(xt)
            assert np.isfinite(pred).all()
            rows.append({'architecture': architecture, 'target': target,
                         'mae': mean_absolute_error([r.target(target) for r in test], pred)})
        runtime.write(out / f'{architecture}_isolation.json', reader.audit)
    runtime.pd.DataFrame(rows).to_csv(out / 'smoke_regression.csv', index=False)
    runtime.write(out / 'completion.json', {'complete': True, 'smoke_only': True,
                                           'epochs': 1, 'architectures': list(ARCHITECTURES)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'smoke'))
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (runtime.ROOT / 'artifacts/runs/.generator_ablation_gpu.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another generator ablation controller holds the GPU queue lock')
        torch.set_num_threads(4)
        torch.backends.cudnn.enabled = False
        if args.command == 'smoke':
            smoke(out)
        else:
            fixed = recipe()
            install_runtime(out)
            wait_for_gpu(out)
            runtime.run(out, recipe=fixed)
            if not (out / 'completion.json').exists():
                raise SystemExit('Execution interrupted; service must resume from checkpoints')


if __name__ == '__main__':
    main()
