import numpy as np
import pytest

from pytc_bench.metrics.segneuron import are_vi

GT = np.array([0, 1, 1, 1, 2, 2, 3, 3, 3, 3])
SEG = np.array([9, 0, 1, 1, 1, 2, 2, 2, 2, 2])


def test_frozen_scores():
    # scikit-image 0.26.0, ignore_labels=(0,). PyTC evaluate_emneuron.py
    # at 1598f3a19f89f9ffd95bd5f063534959cb026a5d defines vi_old.
    expected = {
        "are": 0.3913043478260869,
        "are_precision": 0.7,
        "are_recall": 0.5384615384615384,
        "vi": 1.2354906087515278,
        "vi_split": 0.5283208335737187,
        "vi_merge": 0.707169775177809,
        "vi_old": 1.111941547876375,
        "gt_fg_frac": 0.9,
    }
    assert are_vi(GT, SEG) == pytest.approx(expected, rel=1e-12)
    assert are_vi(np.where(GT == 0, -1, GT), SEG) == pytest.approx(expected)
    assert are_vi(GT, SEG.astype(np.uint64) + 2**60) == pytest.approx(expected)


def test_skimage_parity():
    metrics = pytest.importorskip("skimage.metrics")
    are, precision, recall = metrics.adapted_rand_error(GT, SEG, ignore_labels=(0,))
    split, merge = metrics.variation_of_information(GT, SEG, ignore_labels=(0,))
    assert are_vi(GT, SEG) == pytest.approx(
        {
            "are": are,
            "are_precision": precision,
            "are_recall": recall,
            "vi": split + merge,
            "vi_split": split,
            "vi_merge": merge,
            "vi_old": (split + merge) * 0.9,
            "gt_fg_frac": 0.9,
        },
        rel=1e-7,
    )


@pytest.mark.parametrize(
    "gt,pred",
    [
        ([0, -1], [1, 1]),
        ([1, 2], [2, 2]),
        ([1, 1], [1, 2]),
        ([1, 1, 2, 2], [1, 2, 1, 2]),
        ([1, 1], [1]),
    ],
)
def test_undefined(gt, pred):
    with pytest.raises(ValueError):
        are_vi(np.array(gt), np.array(pred))
