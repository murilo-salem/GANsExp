"""Audited 22/23 counterpart of the scoped 23/24 real R5 CIrededge repair."""
from functools import lru_cache
import numpy as np
from .indices import rrenir_indices

POLICY_2223 = {
    'schema':1, 'season':'2022/23', 'stage':'R5', 'kind':'T', 'attribute':'CIrededge',
    'crop_fids':[2,12,13], 'excluded_pixel_counts':{'2':3,'12':9,'13':1},
    'rule':'Exclude NDVI-selected pixels with nonfinite/nonpositive RedEdge or nonfinite NIR/CIrededge',
    'other_crops':'unchanged', 'synthetic_images':'unchanged', 'other_attributes':'unchanged',
    'image_arrays':'unchanged', 'history_stages':'unchanged',
    'interpretation':'exploratory replication after raw-baseline error and denominator audit',
}


def corrected_cire_2223(image, *, fid, stage='R5', kind='T', original):
    excluded=np.zeros(image.shape[:2],bool)
    if fid not in POLICY_2223['crop_fids'] or stage!='R5' or kind!='T':
        return original,excluded
    indices=rrenir_indices(image)
    vegetation=indices['NDVI']>.3
    if vegetation.sum()<200:vegetation=np.ones(image.shape[:2],bool)
    valid=(np.isfinite(image[...,1])&(image[...,1]>0)&np.isfinite(image[...,2])&np.isfinite(indices['CIrededge']))
    excluded=vegetation&~valid
    if not excluded.any():return original,excluded
    return float(np.mean(indices['CIrededge'][vegetation&valid])),excluded


@lru_cache(maxsize=1)
def cire_position():
    from .pipeline.stage_06_datasets.stage6_features_ortho import parcel_features
    return sorted(parcel_features(np.ones((16,16,3),np.float32))).index('CIrededge')


def corrected_vector(vector, image, *, fid, stage, policy):
    if policy=='valid_real_r5_cire' and stage=='R5':
        indices=rrenir_indices(image)
        vegetation=indices['NDVI']>.3
        if vegetation.sum()<200:vegetation=np.ones(image.shape[:2],bool)
        valid=(np.isfinite(image[...,1])&(image[...,1]>0)&np.isfinite(image[...,2])&np.isfinite(indices['CIrededge']))
        if not (vegetation&~valid).any():return vector
        if not (vegetation&valid).any():raise ValueError('No valid CIrededge pixels')
        result=vector.copy()
        result[cire_position()]=float(np.mean(indices['CIrededge'][vegetation&valid]))
        return result
    if policy!='2223_real_r5_cire':return vector
    index=cire_position()
    value,_=corrected_cire_2223(image,fid=fid,stage=stage,original=float(vector[index]))
    result=vector.copy();result[index]=value
    return result
