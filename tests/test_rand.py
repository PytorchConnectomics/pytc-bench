import numpy as np
import pytest

from pytc_bench.metrics.rand import adapted_rand

GOLDEN = [
    (0.7960363336085879, 0.2411467116357504, 0.17671544715447154),
    (0.8107729530115879, 0.21914171951039668, 0.1664985994397759),
    (0.7987602822502047, 0.22286503756152318, 0.18343994314143566),
]


def _case(seed):
    return np.random.default_rng(seed).integers(0, 7, size=(2, 3, 5, 6), dtype=np.int32)


@pytest.mark.parametrize("seed", range(3))
def test_golden(seed):
    seg, gt = _case(seed)
    assert 0 in seg and 0 in gt
    expected = pytest.approx(GOLDEN[seed], rel=0, abs=1e-12)
    assert adapted_rand(seg, gt, all_stats=True) == expected


def test_pytc_parity(parity_module):
    reference = parity_module("connectomics.metrics.segmentation_numpy")
    for seed in range(23):
        seg, gt = _case(seed)
        assert adapted_rand(seg, gt, all_stats=True) == reference.adapted_rand(
            seg, gt, all_stats=True
        )
