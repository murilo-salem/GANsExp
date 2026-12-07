"""Auditoria somente de leitura dos dados; grava evidências em analysis."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tifffile
from milho_experiment.pipeline.stage_03_attributes.geo import (
    Ortho, read_parcels, to_reflectance, rrenir_indices,
)
from milho_experiment.pipeline.stage_04_phenology.stage4_phenology import resize, parcel_mask, stage_of

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/analysis/auditoria_parcela131'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = ROOT / 'data/raw/safra_2023_2024'
    stage4 = ROOT / 'artifacts/archive/legacy/pipeline/stage4_2324'
    manifest = pd.read_csv(stage4 / 'manifest.csv')
    parcels = {p.fid: p for p in read_parcels(base / 'geometry/Shape_parcelas23_24.shp')}
    rows, pixels, raw_pixels, metadata = [], [], [], {}
    for path in sorted((base / 'orthomosaics').glob('RRENIR_*.tif')):
        stage = stage_of(path)
        selected = manifest[manifest.stage.str.upper() == stage]
        if selected.empty:
            continue
        ortho = Ortho(path)
        with tifffile.TiffFile(path) as tif:
            metadata[stage] = {tag.name: str(tag.value) for tag in tif.pages[0].tags
                               if tag.name in ('GDAL_NODATA', 'GDAL_METADATA', 'ImageDescription',
                                               'ModelPixelScaleTag', 'ModelTiepointTag')}
        for row in selected.itertuples():
            p = parcels[row.fid]
            crop = ortho.crop_bbox(p.bbox)
            regenerated = resize(to_reflectance(crop), 256)
            saved = np.load(stage4 / row.npy)
            idx = rrenir_indices(saved)
            veg = idx['NDVI'] > .3
            if veg.sum() < 200:
                veg = np.ones(saved.shape[:2], bool)
            geometric = parcel_mask(p.points, p.bbox, crop.shape[:2], 256).astype(bool)
            bad = veg & (saved[..., 1] == 0)
            valid = veg & (saved[..., 1] > 0)
            values = idx['CIrededge'][veg]
            rows.append(dict(stage=stage, fid=row.fid, block=row.bloco, dose=row.dose_n,
                             raw_height=crop.shape[0], raw_width=crop.shape[1],
                             raw_re_zero=int((crop[..., 1] == 0).sum()),
                             raw_re_zero_nir_positive=int(((crop[..., 1] == 0) & (crop[..., 2] > 0)).sum()),
                             vegetation_pixels=int(veg.sum()), bad_pixels=int(bad.sum()),
                             bad_outside_polygon=int((bad & ~geometric).sum()),
                             cire_mean=float(values.mean()), cire_median=float(np.median(values)),
                             cire_max=float(values.max()),
                             cire_mean_without_re_zero=float(idx['CIrededge'][valid].mean()),
                             bad_share_of_cire_sum=float(idx['CIrededge'][bad].sum() / values.sum()),
                             reproduction_max_abs=float(np.max(np.abs(saved - regenerated)))))
            if stage == 'R5' and row.fid in (130, 131):
                for y, x in np.argwhere(bad):
                    pixels.append(dict(fid=row.fid, row=int(y), col=int(x),
                                       red=float(saved[y, x, 0]), rededge=float(saved[y, x, 1]),
                                       nir=float(saved[y, x, 2]), ndvi=float(idx['NDVI'][y, x]),
                                       cire=float(idx['CIrededge'][y, x]), inside_polygon=bool(geometric[y, x])))
                for y, x in np.argwhere((crop[..., 1] == 0) & (crop[..., 2] > 0)):
                    raw_pixels.append(dict(fid=row.fid, crop_row=int(y), crop_col=int(x),
                                           red=int(crop[y, x, 0]), rededge=int(crop[y, x, 1]),
                                           nir=int(crop[y, x, 2])))
        del ortho
    df = pd.DataFrame(rows).sort_values(['stage', 'fid'])
    df.to_csv(OUT / 'auditoria_120_recortes.csv', index=False)
    pd.DataFrame(pixels).to_csv(OUT / 'pixels_problematicos_R5.csv', index=False)
    pd.DataFrame(raw_pixels).to_csv(OUT / 'pixels_zero_na_origem_R5.csv', index=False)
    (OUT / 'metadados_geotiff.json').write_text(json.dumps(metadata, indent=2))
    print(df[(df.bad_pixels > 0) | (df.fid == 131)].to_string(index=False))
    print('Maior diferença na reprodução:', df.reproduction_max_abs.max())
    print('Recortes auditados:', len(df))


if __name__ == '__main__':
    main()
