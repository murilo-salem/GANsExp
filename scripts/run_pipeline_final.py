"""CLI equivalent of Notebook_Pipeline_Final.ipynb."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from milho_experiment.final_pipeline import FinalPipeline, GROUPS, Settings, worker


def main():
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        worker(sys.argv[2],sys.argv[3:]);return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['consult','recalculate','retrain'],default='consult')
    p.add_argument('--run-id',default='pipeline_final_v1')
    p.add_argument('--seasons',nargs='+',choices=['2324','2223'],default=['2324','2223'])
    p.add_argument('--input-policy',choices=['frozen','raw'],default='frozen')
    p.add_argument('--include-generators',action='store_true')
    p.add_argument('--without-modern',action='store_true')
    p.add_argument('--n-jobs',type=int,default=4)
    p.add_argument('--device',default='cpu')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    settings=Settings(a.mode,a.run_id,tuple(a.seasons),a.input_policy,not a.without_modern,a.include_generators,a.n_jobs,a.device)
    pipeline=FinalPipeline(settings)
    print(pipeline.plan().to_string(index=False))
    print(pipeline.preflight().to_string(index=False))
    if a.dry_run:return
    pipeline.prepare()
    for group in GROUPS:
        print('\n'+group,flush=True);print(pipeline.execute(group).to_string(index=False))


if __name__=='__main__':main()
