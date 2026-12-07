"""Escolhe banda por GLCM e depois compete 18 GLCMs com cinco índices.

Toda seleção é refeita nos três blocos de treino de cada fold externo.
Os mapas locais são guardados em cache para posterior condicionamento da GAN.
"""
from pathlib import Path
import argparse
import json
import os
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

from milho_experiment.glcm_band_maps import BANDS, maps_for_band
from milho_experiment.pipeline.stage_03_attributes.hyperspectral_features import HARALICK_NAMES
from milho_experiment.pipeline.stage_03_attributes.geo import rrenir_indices
from milho_experiment.temporal import build_season_records, crop_records, load_record

ROOT = Path(__file__).resolve().parents[1]
STAGE4 = Path(os.environ.get('ABC_STAGE4',ROOT / "artifacts/archive/legacy/pipeline/stage4_2324"))
STAGE5 = Path(os.environ.get('ABC_STAGE5',ROOT / "artifacts/runs/2324_5band_features/results"))
TABLE = Path(os.environ.get('ABC_TABLE',ROOT / "data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx"))
SEASON = os.environ.get('ABC_SEASON','2324')
TARGETS = tuple(os.environ.get("ABC_TARGETS", "Biomassa,Produtividade").split(","))
INDICES = ("NDVI", "NDRE", "CIrededge", "SAVI", "EVI2")


def prepare(out: Path, device: str) -> None:
    manifest = pd.read_csv(STAGE5 / "manifest.csv").set_index(["fid", "stage"])
    records = build_season_records(STAGE4, TABLE, "R5", season=SEASON)
    for record in crop_records(records):
        history, _ = load_record(record)
        for stage, refl in zip(record.history_stages, history):
            destination = out / "maps" / str(record.fid) / stage
            destination.mkdir(parents=True, exist_ok=True)
            row = manifest.loc[(record.fid, stage)]
            cube = np.load(STAGE5 / "npy5" / f"{row.tag}.npy").astype(np.float32)
            if cube.shape != (*refl.shape[:2], 5):
                raise ValueError(f"Geometria incompatível: {record.fid}/{stage}")
            # R/RE/NIR devem representar o mesmo recorte nas duas fontes.
            mismatch = float(np.mean(np.abs(cube[..., 2:5] - refl)))
            if mismatch > .05:
                raise ValueError(f"Alinhamento/escala divergente: {record.fid}/{stage}, MAE={mismatch:.3f}")
            for band in BANDS:
                path = destination / f"{band}.npz"
                if not path.exists():
                    np.savez_compressed(path, **maps_for_band(cube, band, device=device))
            indices = rrenir_indices(refl)
            # EVI2 está no extrator canônico de índices RRENIR.
            from milho_experiment.indices import rrenir_indices as canonical_indices
            indices.update(canonical_indices(refl))
            np.savez_compressed(destination / "indices.npz",
                                **{name: np.asarray(indices[name], np.float32) for name in INDICES})
    (out / "prepare.json").write_text(json.dumps({"n_plots":len(records),"stages":list(records[0].history_stages),
        "bands":list(BANDS),"glcm_names":HARALICK_NAMES,"window":5,"levels":8,
        "source":str(STAGE5)},indent=2)+"\n")


def matrix(records, out: Path):
    if any(getattr(r,'members',()) for r in records):
        expanded = crop_records(records)
        x, attrs = matrix(expanded, out)
        positions = {r.fid:i for i,r in enumerate(expanded)}
        groups = [[positions[m.fid] for m in crop_records([r])] for r in records]
        return (np.stack([x[g].mean(axis=0) for g in groups]),
                {k:np.stack([v[g].mean(axis=0) for g in groups]) for k,v in attrs.items()})
    columns = {}
    for band in BANDS:
        for name in HARALICK_NAMES:
            columns[f"{band}:{name}"] = []
    for name in INDICES:
        columns[name] = []
    baseline = []
    for record in records:
        stage_means = []
        attr_means = {key:[] for key in columns}
        for stage in record.history_stages:
            directory = out / "maps" / str(record.fid) / stage
            with np.load(directory / "indices.npz") as indices:
                mask = indices["NDVI"] > .3
                if mask.sum() < 200:
                    mask = np.ones(mask.shape,bool)
                for name in INDICES:
                    attr_means[name].append(float(np.nanmean(indices[name][mask])))
            for band in BANDS:
                with np.load(directory / f"{band}.npz") as maps:
                    for name in HARALICK_NAMES:
                        attr_means[f"{band}:{name}"].append(float(np.mean(maps[name][mask])))
            # Real RRENIR do estádio correspondente, sem observar R5.
            stage_index = record.history_stages.index(stage)
            refl = np.load(record.history_paths[stage_index])
            stage_means.extend(np.mean(refl[mask],axis=0).tolist())
        baseline.append(stage_means)
        for key, values in attr_means.items():
            columns[key].append(values)
    return np.asarray(baseline), {k:np.asarray(v) for k,v in columns.items()}


def score(x, y, groups):
    pred = np.zeros(len(y))
    for tr, va in GroupKFold(3).split(x,y,groups):
        model = ExtraTreesRegressor(n_estimators=100,min_samples_leaf=2,random_state=7,n_jobs=1)
        model.fit(x[tr],y[tr]); pred[va]=model.predict(x[va])
    return float(r2_score(y,pred))


def rank(out: Path) -> None:
    records = build_season_records(STAGE4,TABLE,"R5",season=SEASON)
    x0, attrs = matrix(records,out)
    rows_band=[]; rows_rank=[]
    groups=np.array([r.block for r in records])
    for target in TARGETS:
        y=np.array([r.target(target) for r in records])
        for outer in range(1,5):
            use=(groups!=outer)&np.isfinite(y)
            base=score(x0[use],y[use],groups[use])
            winners={}
            for name in HARALICK_NAMES:
                candidates=[]
                for band in BANDS:
                    key=f"{band}:{name}"
                    value=score(np.column_stack((x0[use],attrs[key][use])),y[use],groups[use])-base
                    rows_band.append(dict(target=target,outer_block=outer,descriptor=name,band=band,delta_r2=value))
                    candidates.append((value,-list(BANDS).index(band),key))
                winners[name]=max(candidates)[2]
            candidates=[*winners.values(),*INDICES]
            selected=[]; current=base
            for step in range(1,5):
                trials=[]
                for candidate in candidates:
                    if candidate in selected: continue
                    xx=np.column_stack([x0[use],*[attrs[a][use] for a in (*selected,candidate)]])
                    value=score(xx,y[use],groups[use])
                    rows_rank.append(dict(target=target,outer_block=outer,step=step,candidate=candidate,
                                          score_r2=value,selected=False))
                    trials.append((value,candidate))
                value,candidate=max(trials,key=lambda item:(item[0],item[1]))
                if value <= current: break
                selected.append(candidate);current=value
                rows_rank[-len(trials)+[t[1] for t in trials].index(candidate)]["selected"]=True
            print(target,outer,selected,flush=True)
    pd.DataFrame(rows_band).to_csv(out/"band_scores.csv",index=False)
    pd.DataFrame(rows_rank).to_csv(out/"attribute_ranking.csv",index=False)
    frame=pd.DataFrame(rows_band)
    fig,axes=plt.subplots(1,len(TARGETS),figsize=(6.5*len(TARGETS),8),layout='constrained',squeeze=False)
    for ax,target in zip(axes.ravel(),TARGETS):
        subset=frame[frame.target==target]
        winners=subset.loc[subset.groupby(['outer_block','descriptor']).delta_r2.idxmax()]
        counts=winners.groupby(['descriptor','band']).size().unstack(fill_value=0)
        counts=counts.reindex(index=HARALICK_NAMES,columns=list(BANDS),fill_value=0)
        image=ax.imshow(counts.to_numpy(),vmin=0,vmax=4,cmap='YlGnBu',aspect='auto')
        ax.set_xticks(range(4),counts.columns)
        ax.set_yticks(range(len(counts)),counts.index,fontsize=8)
        ax.set_title(target)
        for y in range(len(counts)):
            for x in range(4):
                ax.text(x,y,str(counts.iat[y,x]),ha='center',va='center',fontsize=8)
    fig.colorbar(image,ax=axes.ravel().tolist(),label='Folds em que a banda venceu (0–4)',shrink=.55)
    fig.suptitle('Banda vencedora por descritor GLCM · seleção interna',fontsize=14,weight='bold')
    for ext in ('png','svg','pdf'):
        fig.savefig(out/f'glcm_banda_vencedora.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser();ap.add_argument("command",choices=["prepare","rank"])
    ap.add_argument("--out",type=Path,default=ROOT/"artifacts/runs/2324_glcm_band_selection/results")
    ap.add_argument("--device",default="cuda")
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    prepare(args.out,args.device) if args.command=="prepare" else rank(args.out)


if __name__=="__main__": main()
