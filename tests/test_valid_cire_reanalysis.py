"""Regression checks for the zero-denominator defect found in parcel 131."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    'valid_cire_reanalysis',
    Path(__file__).resolve().parents[1] / 'scripts/reavaliar_produtividade_pixels_validos.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_zero_rededge_pixel_does_not_dominate_valid_vegetation():
    image = np.tile(np.array([.1, .4, .6], np.float32), (20, 20, 1))
    image[0, 0] = [0, 0, .02]
    corrected, invalid = module.valid_cire(image)
    assert invalid == 1
    np.testing.assert_allclose(corrected, .5, atol=1e-6)
    assert module.parcel_features(image)['CIrededge'] > 1000


def test_valid_image_preserves_original_aggregation():
    image = np.tile(np.array([.1, .4, .6], np.float32), (20, 20, 1))
    corrected, invalid = module.valid_cire(image)
    assert invalid == 0
    assert corrected == module.parcel_features(image)['CIrededge']


def test_no_valid_denominator_is_missing_not_extreme():
    image = np.tile(np.array([0, 0, .02], np.float32), (20, 20, 1))
    corrected, invalid = module.valid_cire(image)
    assert invalid == 400
    assert np.isnan(corrected)
