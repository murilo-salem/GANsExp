import numpy as np
import pytest
from milho_experiment.parcel131_correction import corrected_cire


def image():
    a = np.tile(np.array([.1, .4, .6], np.float32), (20, 20, 1))
    a[0, 0] = [0, 0, .02]
    return a


def test_only_invalid_denominator_is_excluded_and_image_preserved():
    a = image()
    original = a.copy()
    value, mask = corrected_cire(a, fid=131, stage='R5', kind='T', original=5000.)
    assert mask.sum() == 1 and mask[0, 0]
    np.testing.assert_allclose(value, .5, atol=1e-6)
    np.testing.assert_array_equal(a, original)


@pytest.mark.parametrize('fid,stage,kind', [(130, 'R5', 'T'), (132, 'R5', 'T'),
                                         (131, 'R2', 'T'), (131, 'R5', 'S'),
                                         (131, 'V8', 'H')])
def test_outside_scope_preserves_value_and_has_no_mask(fid, stage, kind):
    value, mask = corrected_cire(image(), fid=fid, stage=stage, kind=kind, original=5000.)
    assert value == 5000. and not mask.any()


def test_empty_valid_sample_is_missing():
    a = np.tile(np.array([0, 0, .02], np.float32), (20, 20, 1))
    value, mask = corrected_cire(a, fid=131, stage='R5', kind='T', original=2e6)
    assert np.isnan(value) and mask.all()
