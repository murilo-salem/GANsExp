"""Reproduce the isolated RTX 5090 / CUDA 13.0 Mamba build without changing system CUDA."""
from pathlib import Path
import hashlib
import io
import json
import os
import runpy
import shutil
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/runs/2324_generator_ablation_e2000/setup'
MAMBA_SHA = '104cc47e9101e5401a675fa2b784f2952b9b037f3b1dd83b5ac544394e95d028'
MAMBA_URL = ('https://files.pythonhosted.org/packages/af/48/'
             'aa7bec0efc7453fa0512276c0069c854bf684219050294266534bfef34bb/'
             'mamba_ssm-2.3.2.post1.tar.gz')


def main():
    environment = ROOT / '.venv_generator_ablation'
    python = environment / 'bin/python'
    uv = shutil.which('uv')
    if not uv:
        raise RuntimeError('uv is required')
    if not python.exists():
        subprocess.run([uv, 'venv', str(environment), '--python', str(ROOT / '.venv/bin/python'),
                        '--system-site-packages'], check=True)
    site = Path(subprocess.check_output([str(python), '-c',
        'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip())
    base = subprocess.check_output([str(ROOT / '.venv/bin/python'), '-c',
        'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip()
    (site / 'project_base.pth').write_text(base + '\n' + str(ROOT / 'src') + '\n')
    extras = runpy.run_path(str(ROOT / 'scripts/setup_modern_gan_environment.py'))['EXTRAS']
    packages = [*extras, 'transformers==5.23.0', 'tokenizers==0.23.3', 'regex==2026.11.15',
                'nvidia-cuda-nvcc==13.0.88', 'nvidia-cuda-crt==13.0.88',
                'nvidia-cuda-runtime==13.0.96', 'nvidia-nvvm==13.0.88', 'nvidia-cuda-cccl==13.0.85']
    subprocess.run([uv, 'pip', 'install', '--python', str(python), '--no-deps', *packages], check=True)
    toolkit = site / 'nvidia/cu13'
    header = toolkit / 'include/crt/math_functions.h'
    text = header.read_text().replace('rsqrt(double x);', 'rsqrt(double x) __THROW;')
    text = text.replace('rsqrtf(float x);', 'rsqrtf(float x) __THROW;')
    temporary = header.with_suffix('.local.tmp')
    temporary.write_text(text)
    temporary.replace(header)  # Do not modify uv's hard-linked package cache.
    cudart = toolkit / 'lib/libcudart.so'
    if not cudart.exists():
        cudart.symlink_to('libcudart.so.13')
    OUT.mkdir(parents=True, exist_ok=True)
    source = OUT / 'mamba_ssm-2.3.2.post1'
    if not source.exists():
        data = urllib.request.urlopen(MAMBA_URL, timeout=120).read()
        if hashlib.sha256(data).hexdigest() != MAMBA_SHA:
            raise ValueError('Mamba source checksum mismatch')
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(OUT, filter='data')
    setup = source / 'setup.py'
    text = setup.read_text()
    start = text.find('        cc_flag.append("-gencode")')
    if start >= 0:
        end = text.index('\n\n    # HACK:', start)
        text = text[:start] + '        cc_flag += ["-gencode", "arch=compute_120,code=sm_120"]\n' + text[end:]
        setup.write_text(text)
    manifest = {'version': '2.3.2.post1', 'url': MAMBA_URL, 'sdist_sha256': MAMBA_SHA,
                'setup_sha256': hashlib.sha256(setup.read_bytes()).hexdigest(),
                'adaptation': 'Build only sm_120 for RTX 5090; selective scan source unchanged',
                'cuda_nvcc': '13.0.88', 'cuda_runtime': '13.0.96', 'cuda_cccl': '13.0.85',
                'compiler': 'g++-13',
                'cuda_header_compatibility_patch':
                    'rsqrt(double) and rsqrtf(float) declarations gain __THROW to match glibc 2.42',
                'patched_math_header_sha256': hashlib.sha256(header.read_bytes()).hexdigest()}
    (OUT / 'mamba_build_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    check = subprocess.run([str(python), '-c', 'import torch; import selective_scan_cuda; import mamba_ssm'],
                           capture_output=True)
    if check.returncode:
        env = {**os.environ, 'CUDA_HOME': str(toolkit), 'PATH': str(toolkit / 'bin') + ':' + os.environ['PATH'],
               'MAX_JOBS': '2', 'CXX': '/usr/bin/g++-13', 'CC': '/usr/bin/gcc-13', 'MAMBA_FORCE_BUILD': 'TRUE'}
        with (OUT / 'mamba_install.log').open('w') as log:
            subprocess.run([uv, 'pip', 'install', '--python', str(python), '--no-deps',
                            '--no-build-isolation', str(source)], env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    subprocess.run([str(python), '-c', 'import torch; import selective_scan_cuda; import mamba_ssm; '
                    'print("Mamba CUDA import passed")'], check=True)


if __name__ == '__main__':
    main()
