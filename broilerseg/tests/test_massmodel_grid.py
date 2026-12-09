import numpy as np
import pytest

from broilerseg.massmodel import adjust_mask


def test_fractional_offsets_rejected():
    from broilerseg.massmodel import build_feature_table
    with pytest.raises(ValueError, match="whole pixels"):
        build_feature_table(None, [0, 0.5], [0.0], [None])


def test_adjust_mask_integer():
    m = np.zeros((20, 20), bool)
    m[8:12, 8:12] = True
    assert adjust_mask(m, 1).sum() > m.sum() > adjust_mask(m, -1).sum()
