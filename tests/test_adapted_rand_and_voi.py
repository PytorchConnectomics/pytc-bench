"""One overlap table gives the same adapted Rand and VOI as the separate functions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import entropy

from pytc_bench.metrics import segmentation as sn
from pytc_bench.metrics.rand import adapted_rand
from pytc_bench.metrics.segmentation import adapted_rand_and_voi, voi


def _volumes(seed: int, background: bool):
    rng = np.random.default_rng(seed)
    low = 0 if background else 1
    gt = np.repeat(rng.integers(low, 9, size=(6, 8, 8)), 4, axis=0).astype(np.int64)
    seg = np.repeat(rng.integers(low, 13, size=(8, 8, 8)), 3, axis=0).astype(np.int64)
    return seg, gt


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("background", [True, False])
def test_matches_separate_metrics(seed, background):
    seg, gt = _volumes(seed, background)
    combined = adapted_rand_and_voi(seg, gt)
    separate = (*adapted_rand(seg, gt, all_stats=True), *voi(seg, gt))
    assert separate[0] > 0.05 and separate[3] > 0.05 and separate[4] > 0.05
    np.testing.assert_allclose(combined, separate, rtol=1e-12, atol=1e-12)


def test_perfect_segmentation_scores_zero():
    _, gt = _volumes(0, True)
    are, precision, recall, split, merge = adapted_rand_and_voi(gt * 3, gt)
    assert are == pytest.approx(0.0, abs=1e-12)
    assert (precision, recall) == pytest.approx((1.0, 1.0))
    assert (split, merge) == pytest.approx((0.0, 0.0), abs=1e-12)


def test_voi_counts_predicted_background_but_ignores_truth_background():
    gt = np.array([0, 1, 1])
    pred = np.array([2, 0, 2])
    assert voi(pred, gt) == pytest.approx((1.0, 0.0))
    assert voi(np.array([0, 0]), np.array([1, 2])) == pytest.approx((0.0, 1.0))
    assert voi(pred, gt, ignore_reconstruction=[0]) == (0.0, 0.0)


def test_voi_without_kept_voxels():
    with pytest.raises(ZeroDivisionError):
        voi(np.array([1, 2]), np.array([0, 0]))


def _dense_rand(seg, gt):
    table = np.zeros((int(gt.max()) + 1, int(seg.max()) + 1))
    np.add.at(table, (gt, seg), 1)
    fg = table[1:]
    matched = fg[:, 1:]
    missed = fg[:, 0].sum() / gt.size
    joint = (matched**2).sum() + missed
    precision = joint / ((matched.sum(axis=0) ** 2).sum() + missed)
    recall = joint / (fg.sum(axis=1) ** 2).sum()
    return 1 - 2 * precision * recall / (precision + recall), precision, recall


def _dense_voi(seg, gt, ignore_seg=(), ignore_gt=(0,)):
    keep = ~np.isin(seg, ignore_seg) & ~np.isin(gt, ignore_gt)
    _, rows = np.unique(gt[keep], return_inverse=True)
    _, cols = np.unique(seg[keep], return_inverse=True)
    joint = np.zeros((rows.max() + 1, cols.max() + 1))
    np.add.at(joint, (rows, cols), 1)
    h_joint = entropy(joint.ravel(), base=2)
    return tuple(h_joint - entropy(joint.sum(axis=axis), base=2) for axis in (1, 0))


def _random_labels(seed, gt_background, seg_background, shape=(12, 10, 9)):
    """Blocky labels (runs) with voxel noise, so both run merging and lone voxels occur."""
    rng = np.random.default_rng(seed)
    coarse = tuple(-(-s // 3) for s in shape)

    def one(low, high):
        vol = rng.integers(low, high, size=coarse)
        for axis in range(3):
            vol = np.repeat(vol, 3, axis=axis)
        vol = vol[tuple(slice(0, s) for s in shape)].copy()
        noise = rng.random(shape) < 0.15
        vol[noise] = rng.integers(low, high, size=int(noise.sum()))
        return vol.astype(np.int64)

    return one(0 if seg_background else 1, 17), one(0 if gt_background else 1, 11)


def _spread_ids(labels, seed):
    """Map non-zero labels to sparse IDs near 2**40 (0 stays background)."""
    rng = np.random.default_rng(seed)
    lut = (2**40 - rng.choice(10**6, size=int(labels.max()) + 1, replace=False)).astype(np.uint64)
    lut[0] = 0
    return lut[labels]


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("gt_background", [True, False])
@pytest.mark.parametrize("seg_background", [True, False])
@pytest.mark.parametrize("variant", ["int64", "uint32", "uint8", "huge_ids", "float32"])
@pytest.mark.parametrize("piece_voxels", [None, 7, 200])
def test_slab_counts_match_dense_reference(
    seed, gt_background, seg_background, variant, piece_voxels, monkeypatch
):
    seg, gt = _random_labels(seed, gt_background, seg_background)
    expected = (*_dense_rand(seg, gt), *_dense_voi(seg, gt))

    if variant == "huge_ids":
        seg, gt = _spread_ids(seg, seed), _spread_ids(gt, seed + 100)
        ignore_seg, ignore_gt = [0, int(seg[seg != 0].flat[0])], [0, int(gt[gt != 0].flat[0])]
    else:
        seg, gt = seg.astype(variant), gt.astype(variant)
        ignore_seg, ignore_gt = [0, 3], [0, 2]
    expected_ignore = _dense_voi(seg, gt, ignore_seg, ignore_gt)
    seg_dtype, gt_dtype = seg.dtype, gt.dtype

    if piece_voxels is not None:
        # Smaller than one axis-0 slice (7) and smaller than the volume (200), with a low
        # pending limit, so slab iteration, in-slice pieces and count merging all run.
        monkeypatch.setattr(sn, "_COUNT_PIECE_VOXELS", piece_voxels)
        monkeypatch.setattr(sn, "_COUNT_PENDING_PAIRS", 50)

    are_stats = sn._adapted_rand_from_counts(*sn.label_pair_counts(seg, gt))
    np.testing.assert_allclose(are_stats, expected[:3], rtol=1e-12, atol=0)
    if variant not in {"huge_ids", "float32"}:
        np.testing.assert_allclose(
            adapted_rand(seg, gt, all_stats=True), expected[:3], rtol=1e-12, atol=0
        )
        assert adapted_rand(seg, gt) == pytest.approx(are_stats[0], rel=1e-12, abs=0)
    np.testing.assert_allclose(sn.voi(seg, gt), expected[3:], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(sn.adapted_rand_and_voi(seg, gt), expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        sn.voi(seg, gt, ignore_reconstruction=ignore_seg, ignore_groundtruth=ignore_gt),
        expected_ignore,
        rtol=1e-12,
        atol=1e-14,
    )
    assert all(isinstance(v, np.floating) for v in are_stats)
    assert (seg.dtype, gt.dtype) == (seg_dtype, gt_dtype)


def test_count_table_is_exact_and_compact():
    seg, gt = _random_labels(3, True, True)
    seg, gt = _spread_ids(seg, 3), _spread_ids(gt, 4)
    gt_ids, seg_ids, counts, n = sn.label_pair_counts(seg, gt)
    pairs, expected = np.unique(np.stack([gt.ravel(), seg.ravel()]), axis=1, return_counts=True)
    assert n == gt.size and gt_ids.dtype == gt.dtype and seg_ids.dtype == seg.dtype
    np.testing.assert_array_equal(np.stack([gt_ids, seg_ids]), pairs)
    np.testing.assert_array_equal(counts, expected)


def test_non_contiguous_and_2d_inputs():
    seg, gt = _random_labels(5, True, True)
    expected = _dense_rand(seg, gt)
    seg_t, gt_t = np.asfortranarray(seg)[::1], np.asfortranarray(gt)
    np.testing.assert_allclose(adapted_rand(seg_t, gt_t, all_stats=True), expected, rtol=1e-12)
    np.testing.assert_allclose(adapted_rand_and_voi(seg_t, gt_t), (*expected, *_dense_voi(seg, gt)))
    np.testing.assert_allclose(
        adapted_rand(seg[::2, :, ::-1], gt[::2, :, ::-1], all_stats=True),
        _dense_rand(seg[::2, :, ::-1], gt[::2, :, ::-1]),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        adapted_rand(seg[0], gt[0], all_stats=True), _dense_rand(seg[0], gt[0]), rtol=1e-12
    )


def test_bad_inputs_raise():
    seg, gt = _random_labels(0, True, True)
    with pytest.raises(ValueError, match="same shape"):
        adapted_rand(seg[1:], gt)
    with pytest.raises(ValueError, match="non-negative"):
        adapted_rand_and_voi(seg - 5, gt)
    with pytest.raises(ValueError, match="non-negative"):
        voi(seg, gt - 5)


def test_adapted_rand_counts_above_int64_square_limit():
    """Counts above 3.04e9 overflow an int64 square; the score must not."""
    from fractions import Fraction

    # (gt, seg, voxels): gt 0 is ignored, seg 0 feeds the c term only.
    table = [
        (0, 0, 5_000_000_000),
        (0, 7, 4_000_000_000),
        (2**40, 7, 3_200_000_000),
        (2**40, 9, 3_100_000_001),
        (2**40, 0, 3_300_000_000),
        (5, 9, 6_000_000_007),
        (5, 11, 12),
    ]
    n = sum(v for _, _, v in table)
    fg = [(g, s, v) for g, s, v in table if g != 0]
    sum_c = sum(v for _, s, v in fg if s == 0)
    rows = {g: sum(v for gg, _, v in fg if gg == g) for g, _, _ in fg}
    cols = {s: sum(v for _, ss, v in fg if ss == s) for _, s, _ in fg if s != 0}
    sum_a = sum(v * v for v in rows.values())
    sum_b = sum(v * v for v in cols.values()) + Fraction(sum_c, n)
    sum_ab = sum(v * v for _, s, v in fg if s != 0) + Fraction(sum_c, n)
    precision, recall = sum_ab / sum_b, sum_ab / sum_a
    are = 1 - 2 * precision * recall / (precision + recall)
    assert max(rows.values()) ** 2 > 2**63  # the int64 path would have wrapped

    got = sn._adapted_rand_from_counts(
        np.array([g for g, _, _ in table], dtype=np.uint64),
        np.array([s for _, s, _ in table], dtype=np.uint32),
        np.array([v for _, _, v in table], dtype=np.int64),
        n,
    )
    np.testing.assert_allclose(got, (float(are), float(precision), float(recall)), rtol=1e-13)


def test_adapted_rand_and_voi_is_exported():
    assert "adapted_rand_and_voi" in sn.__all__
