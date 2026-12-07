"""Correção explícita e restrita do CIrededge real da parcela 131 em R5.

Não muda o extrator padrão, outros atributos, outras parcelas ou sintéticos.
"""
import numpy as np
from .indices import rrenir_indices

POLICY = {
    'schema': 1, 'fid': 131, 'stage': 'R5', 'kind': 'T',
    'attribute': 'CIrededge',
    'rule': 'Exclude NDVI-selected pixels with nonfinite/nonpositive RedEdge or nonfinite NIR/CIrededge',
    'other_parcels': 'unchanged', 'synthetic_images': 'unchanged',
    'other_attributes': 'unchanged', 'image_arrays': 'unchanged',
}


def corrected_cire(image, *, fid, stage, kind, original):
    """Retorna valor e máscara de exclusão; fora do escopo preserva original."""
    excluded = np.zeros(image.shape[:2], dtype=bool)
    if fid != 131 or stage != 'R5' or kind != 'T':
        return original, excluded
    indices = rrenir_indices(image)
    vegetation = indices['NDVI'] > .3
    if vegetation.sum() < 200:
        vegetation = np.ones(image.shape[:2], dtype=bool)
    valid = (np.isfinite(image[..., 1]) & (image[..., 1] > 0) &
             np.isfinite(image[..., 2]) & np.isfinite(indices['CIrededge']))
    excluded = vegetation & ~valid
    if not excluded.any():
        return original, excluded
    selected = vegetation & valid
    value = float(np.mean(indices['CIrededge'][selected])) if selected.any() else np.nan
    return value, excluded
