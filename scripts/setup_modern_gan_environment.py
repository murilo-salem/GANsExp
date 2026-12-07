"""Optional isolated dependencies; the project's existing PyTorch is untouched."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/runs/2324_modern_gan_ablation_6h/setup'
EXTRAS=['einops==0.8.2','timm==1.0.31','fvcore==0.1.5.post20221221','iopath==0.1.10',
        'yacs==0.1.8','portalocker==4.4.2','huggingface-hub==2.4.0','safetensors==0.8.0',
        'ninja==1.13.2','setuptools==84.2.1','wheel==0.48.0']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retry-mamba',action='store_true')
    args=parser.parse_args()
    environment=ROOT/'.venv_gan_ablation'
    if not (environment/'bin/python').exists():
        subprocess.run(['uv','venv',str(environment),'--python',sys.executable,'--system-site-packages'],check=True)
    # Parent venv .pth files are not processed recursively: explicitly expose src.
    site=subprocess.check_output([str(environment/'bin/python'),'-c',
                                  'import sysconfig;print(sysconfig.get_paths()["purelib"])'],text=True).strip()
    parent_site=subprocess.check_output([str(ROOT/'.venv/bin/python'),'-c',
                                         'import sysconfig;print(sysconfig.get_paths()["purelib"])'],text=True).strip()
    (Path(site)/'project_base.pth').write_text(parent_site+'\n'+str(ROOT/'src')+'\n')
    subprocess.run(['uv','pip','install','--python',str(environment/'bin/python'),'--no-deps',*EXTRAS],check=True)
    OUT.mkdir(parents=True,exist_ok=True)
    log=OUT/'mamba_install.log'
    if not log.exists() or args.retry_mamba:
        with log.open('w') as stream:
            try:
                result=subprocess.run(['uv','pip','install','--python',str(environment/'bin/python'),
                                       '--no-deps','--no-build-isolation','mamba-ssm==2.3.2.post1'],
                                      env={**os.environ,'CUDA_HOME':'/usr/local/cuda','MAX_JOBS':'4',
                                           'PATH':'/usr/local/cuda/bin:'+os.environ['PATH']},
                                      stdout=stream,stderr=subprocess.STDOUT,timeout=1200,check=False)
                print('Mamba installation exit code:',result.returncode)
            except subprocess.TimeoutExpired:
                print('Mamba setup exceeded 20 minutes; preflight will exclude it if unavailable.')
    print('Isolated interpreter:',environment/'bin/python')


if __name__=='__main__':main()
