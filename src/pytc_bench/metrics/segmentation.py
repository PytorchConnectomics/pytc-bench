"""Voxel segmentation metrics using counts of observed label pairs."""

from __future__ import annotations

import numpy as np

from .rand import adapted_rand

__all__ = [
    "adapted_rand",
    "adapted_rand_and_voi",
    "adapted_rand_oracle",
    "instance_matching",
    "instance_matching_simple",
    "label_pair_counts",
    "matching_criteria",
    "voi",
]


# Voxels compared at once, and run records held before they are summed. Together they
# bound the scratch memory of label_pair_counts whatever the volume size.
_COUNT_PIECE_VOXELS = 1 << 21
_COUNT_PENDING_PAIRS = 1 << 21


def _label_slab(labels):
    """One axis-0 slab as a flat array; a non-integer dtype is truncated to int64."""
    labels = np.asarray(labels)
    if not np.issubdtype(labels.dtype, np.integer):
        labels = labels.astype(np.int64)
    return labels.reshape(-1)


def _sum_label_pairs(gt_ids, seg_ids, counts):
    """Sum ``counts`` over equal (gt, seg) pairs; the result is sorted by (gt, seg)."""
    unique_gt, gt_index = np.unique(gt_ids, return_inverse=True)
    unique_seg, seg_index = np.unique(seg_ids, return_inverse=True)
    key = gt_index.astype(np.int64) * len(unique_seg) + seg_index
    order = np.argsort(key)
    key = key[order]
    first = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
    key = key[first]
    return (
        unique_gt[key // len(unique_seg)],
        unique_seg[key % len(unique_seg)],
        np.add.reduceat(counts[order], first),
    )


def label_pair_counts(seg, gt):
    """Voxel counts per (gt label, seg label) pair, and the voxel count.

    Returns ``(gt_ids, seg_ids, counts, n)``: one entry per label pair that occurs, in
    the label dtype of each input, with int64 ``counts`` summing to ``n``. The volumes
    are read in slabs along axis 0 and each slab is reduced to runs of equal label
    pairs. Small dense tables use buffered integer histograms.
    """
    if seg.shape != gt.shape:
        raise ValueError(
            f"seg and gt must have the same shape. Got seg.shape={seg.shape}, gt.shape={gt.shape}"
        )
    if gt.ndim == 0:
        seg, gt = seg.reshape(1), gt.reshape(1)
    n = int(np.prod(gt.shape, dtype=np.int64))
    if n == 0:
        raise ValueError("seg and gt must not be empty.")

    if (
        isinstance(gt, np.ndarray)
        and isinstance(seg, np.ndarray)
        and np.issubdtype(gt.dtype, np.integer)
        and np.issubdtype(seg.dtype, np.integer)
        and n <= (1 << 23)
    ):
        gt_min = int(gt.min())
        seg_min = int(seg.min())
        if gt_min < 0 or seg_min < 0:
            raise ValueError("seg and gt labels must be non-negative.")
        nx = 1 + int(gt.max())
        ny = 1 + int(seg.max())
        if nx * ny <= (1 << 20):
            counts = np.zeros(nx * ny, dtype=np.int64)
            for truth, pred in np.nditer(
                (gt, seg),
                flags=["external_loop", "buffered"],
                buffersize=_COUNT_PIECE_VOXELS,
            ):
                # The bounds above guarantee that even uint64 inputs fit the signed key.
                key = np.multiply(truth, ny, dtype=np.int64, casting="unsafe")
                np.add(key, pred, out=key, dtype=np.int64, casting="unsafe")
                counts += np.bincount(key, minlength=nx * ny)
            nz = np.flatnonzero(counts)
            return (
                (nz // ny).astype(gt.dtype, copy=False),
                (nz % ny).astype(seg.dtype, copy=False),
                counts[nz].astype(np.int64, copy=False),
                n,
            )

    piece = _COUNT_PIECE_VOXELS
    slab_depth = max(1, piece // (n // gt.shape[0]))
    pending = []
    n_pending = 0
    pending_limit = _COUNT_PENDING_PAIRS
    for z in range(0, gt.shape[0], slab_depth):
        truth_slab = _label_slab(gt[z : z + slab_depth])
        pred_slab = _label_slab(seg[z : z + slab_depth])
        for i in range(0, truth_slab.size, piece):
            truth = truth_slab[i : i + piece]
            pred = pred_slab[i : i + piece]
            change = truth[1:] != truth[:-1]
            change |= pred[1:] != pred[:-1]
            starts = np.concatenate(([0], np.flatnonzero(change) + 1))
            pending.append((truth[starts], pred[starts], np.diff(starts, append=truth.size)))
            n_pending += starts.size
        if n_pending > pending_limit:
            pending = [_sum_label_pairs(*map(np.concatenate, zip(*pending)))]
            n_pending = pending[0][0].size
            pending_limit = max(pending_limit, 2 * n_pending)

    gt_ids, seg_ids, counts = _sum_label_pairs(*map(np.concatenate, zip(*pending)))
    if gt_ids.min() < 0 or seg_ids.min() < 0:
        raise ValueError("seg and gt labels must be non-negative.")
    return gt_ids, seg_ids, counts, n


def _adapted_rand_from_counts(gt_ids, seg_ids, counts, n):
    """Adapted Rand error, precision and recall from the (gt, seg) voxel-count table.

    Ground-truth label 0 is excluded. Voxels of the remaining ground truth that fall on
    seg label 0 count in the ground-truth sizes and add ``sum / n`` to both the seg and
    the overlap term. Squares are taken in float64: an int64 count above 3.04e9 wraps.
    """
    foreground = gt_ids != 0
    gt_ids, seg_ids = gt_ids[foreground], seg_ids[foreground]
    counts = counts[foreground].astype(np.float64)
    labeled = seg_ids != 0

    a_i = np.bincount(np.unique(gt_ids, return_inverse=True)[1], weights=counts)
    b_i = np.bincount(np.unique(seg_ids[labeled], return_inverse=True)[1], weights=counts[labeled])
    c = np.sum(counts[~labeled]) / n

    sumA = np.sum(a_i * a_i)
    sumB = np.sum(b_i * b_i) + c
    sumAB = np.sum(counts[labeled] * counts[labeled]) + c

    precision = sumAB / sumB
    recall = sumAB / sumA

    fScore = 2.0 * precision * recall / (precision + recall)
    are = 1.0 - fScore
    return are, precision, recall


def _voi_from_counts(gt_ids, seg_ids, counts, ignore_seg, ignore_gt):
    keep = ~np.isin(gt_ids, ignore_gt) & ~np.isin(seg_ids, ignore_seg)
    joint = counts[keep].astype(np.float64)
    if not joint.size:
        raise ZeroDivisionError("VOI is undefined when all voxels are ignored")
    total = joint.sum()

    def conditional_entropy(labels):
        _, index = np.unique(labels[keep], return_inverse=True)
        marginal = np.bincount(index, weights=joint)
        return np.sum(joint * np.log2(marginal[index] / joint)) / total

    return conditional_entropy(gt_ids), conditional_entropy(seg_ids)


def adapted_rand_and_voi(seg, gt):
    """Adapted Rand and VOI from one label-overlap table.

    Building the table is the cost of both metrics on a large volume, so compute it once
    when both are wanted. Returns ``(are, precision, recall, voi_split, voi_merge)``,
    equal to ``adapted_rand(seg, gt, all_stats=True)`` and ``voi(seg, gt)``.
    """
    gt_ids, seg_ids, counts, n = label_pair_counts(seg, gt)
    are, precision, recall = _adapted_rand_from_counts(gt_ids, seg_ids, counts, n)
    # voi() ignores ground-truth background only.
    split, merge = _voi_from_counts(gt_ids, seg_ids, counts, [], [0])
    return are, precision, recall, split, merge


def voi(reconstruction, groundtruth, ignore_reconstruction=None, ignore_groundtruth=None):
    """Return split and merge entropy in bits. By default only ground truth 0 is ignored."""
    gt_ids, seg_ids, counts, _ = label_pair_counts(reconstruction, groundtruth)
    return _voi_from_counts(
        gt_ids,
        seg_ids,
        counts,
        () if ignore_reconstruction is None else ignore_reconstruction,
        (0,) if ignore_groundtruth is None else ignore_groundtruth,
    )


def adapted_rand_oracle(seg, gt, gt_ids=None):
    """Rank truth objects by the Rand error removed by correcting each one alone.

    Return (id, corrected error, improvement) rows and the baseline error.
    Background and absent IDs are skipped. Repeated requests retain their order on ties.
    """
    gt_labels, seg_labels, counts, n = label_pair_counts(seg, gt)

    # Baseline quantities (exclude GT background). One row per GT segment: a_i is its
    # size and c its overlap with pred background; its overlaps with pred segments are
    # b_counts[row_start[i]:row_start[i + 1]], in pred columns b_cols, ordered by pred ID.
    foreground = gt_labels != 0
    gt_labels, seg_labels = gt_labels[foreground], seg_labels[foreground]
    counts = counts[foreground].astype(np.float64)
    labeled = seg_labels != 0
    unique_gt, row = np.unique(gt_labels, return_inverse=True)

    a_i = np.bincount(row, weights=counts, minlength=len(unique_gt))  # GT row sums
    c = np.bincount(row[~labeled], weights=counts[~labeled], minlength=len(unique_gt))
    b_cols = np.unique(seg_labels[labeled], return_inverse=True)[1]
    b_counts = counts[labeled]
    b_i = np.bincount(b_cols, weights=b_counts)  # pred col sums (excl bg)
    row_start = np.searchsorted(row[labeled], np.arange(len(unique_gt) + 1))

    sum_c = np.sum(c)
    sumA = np.sum(a_i * a_i)
    sumB = np.sum(b_i * b_i) + sum_c / n
    sumAB = np.sum(b_counts * b_counts) + sum_c / n

    def error(joint, predicted):
        precision = joint / predicted if predicted > 0 else 0
        recall = joint / sumA if sumA > 0 else 0
        total = precision + recall
        return 1.0 - 2.0 * precision * recall / total if total > 0 else 1.0

    are_base = error(sumAB, sumB)
    row_of = {g_id: row_idx for row_idx, g_id in enumerate(unique_gt.tolist())}
    if gt_ids is None:
        gt_ids = unique_gt
    else:
        gt_ids = np.asarray(gt_ids)

    results = []
    for g_id in gt_ids:
        g_id = int(g_id)
        row_idx = row_of.get(g_id)  # background and absent IDs have no row
        if row_idx is None:
            continue

        row_entries = slice(row_start[row_idx], row_start[row_idx + 1])
        overlaps = b_counts[row_entries]
        g_size = a_i[row_idx]
        missing = c[row_idx] / n
        # Move the row into a fresh prediction column, leaving truth sizes unchanged.
        new_sumAB = sumAB - np.sum(overlaps * overlaps) - missing + g_size * g_size
        new_sumB = sumB - missing
        for val, old_bi in zip(overlaps.tolist(), b_i[b_cols[row_entries]].tolist()):
            new_bi = old_bi - val
            new_sumB = new_sumB - old_bi * old_bi + new_bi * new_bi
        are_oracle = error(new_sumAB, new_sumB + g_size * g_size)
        delta = are_base - are_oracle
        results.append((g_id, are_oracle, delta))

    results.sort(key=lambda x: -x[2])
    return results, are_base


# Instance matching adapted from https://github.com/stardist/stardist
def _check_label_array(y, name):
    if (
        not isinstance(y, np.ndarray)
        or not np.issubdtype(y.dtype, np.integer)
        or (y.size and y.min() < 0)
    ):
        raise ValueError(f"{name} must be an array of non-negative integers.")


def _safe_divide(x, y, eps=1e-10):
    if np.isscalar(x) and np.isscalar(y):
        return x / y if np.abs(y) > eps else 0.0
    else:
        out = np.zeros(np.broadcast(x, y).shape, np.float32)
        np.divide(x, y, out=out, where=np.abs(y) > eps)
        return out


def intersection_over_union(overlap):
    _check_label_array(overlap, "overlap")
    if not overlap.any():
        return overlap
    return _safe_divide(
        overlap, overlap.sum(axis=0, keepdims=True) + overlap.sum(axis=1, keepdims=True) - overlap
    )


def intersection_over_true(overlap):
    _check_label_array(overlap, "overlap")
    if not overlap.any():
        return overlap
    return _safe_divide(overlap, overlap.sum(axis=1, keepdims=True))


def intersection_over_pred(overlap):
    _check_label_array(overlap, "overlap")
    if not overlap.any():
        return overlap
    return _safe_divide(overlap, overlap.sum(axis=0, keepdims=True))


matching_criteria = {
    "iou": intersection_over_union,
    "iot": intersection_over_true,
    "iop": intersection_over_pred,
}


def _matching_scores(y_true, y_pred, criterion):
    """Matching scores of the object pairs that overlap, from the voxel-count table.

    Returns ``(true_ids, pred_ids, rows, cols, scores)``: the sorted non-zero labels of
    each input and, per overlapping (true, pred) object pair in (row, col) order, its
    indices into them and its float32 score. Every other pair scores 0. These are the
    non-zero entries of ``matching_criteria[criterion](overlap)[1:, 1:]`` on the
    sequentially relabeled volumes, without relabeling or a dense table.
    """
    _check_label_array(y_true, "y_true")
    _check_label_array(y_pred, "y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true ({y_true.shape}) and y_pred ({y_pred.shape}) have different shapes"
        )
    if criterion not in matching_criteria:
        raise ValueError(f"Matching criterion '{criterion}' not supported.")

    gt_ids, seg_ids, counts, _ = label_pair_counts(y_pred, y_true)
    counts = counts.astype(np.float64)
    true_ids, rows = np.unique(gt_ids, return_inverse=True)
    pred_ids, cols = np.unique(seg_ids, return_inverse=True)
    n_pixels_true = np.bincount(rows, weights=counts)[rows]
    n_pixels_pred = np.bincount(cols, weights=counts)[cols]
    denominator = {
        "iou": n_pixels_pred + n_pixels_true - counts,
        "iot": n_pixels_true,
        "iop": n_pixels_pred,
    }[criterion]
    scores = _safe_divide(counts, denominator)

    foreground = (gt_ids != 0) & (seg_ids != 0)
    true_bg, pred_bg = int(true_ids[0] == 0), int(pred_ids[0] == 0)
    return (
        true_ids[true_bg:],
        pred_ids[pred_bg:],
        rows[foreground] - true_bg,
        cols[foreground] - pred_bg,
        scores[foreground],
    )


def _match_stats(criterion, thresh, n_true, n_pred, tp):
    fp, fn = n_pred - tp, n_true - tp
    return {
        "criterion": criterion,
        "thresh": thresh,
        "fp": fp,
        "tp": tp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp else 0,
        "recall": tp / (tp + fn) if tp else 0,
        "accuracy": tp / (tp + fp + fn) if tp else 0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0,
        "n_true": n_true,
        "n_pred": n_pred,
    }


def instance_matching(y_true, y_pred, thresh=0.5, criterion="iou", report_matches=False):
    """Match objects one-to-one, maximizing passing pairs and breaking ties by score.

    A sequence of thresholds returns one result per threshold. When requested,
    matched_pairs also includes assigned pairs below the threshold.
    """
    from scipy.optimize import linear_sum_assignment

    if thresh is None:
        thresh = 0
    thresh = float(thresh) if np.isscalar(thresh) else map(float, thresh)

    true_ids, pred_ids, rows, cols, pair_scores = _matching_scores(y_true, y_pred, criterion)
    n_true, n_pred = len(true_ids), len(pred_ids)
    n_matched = min(n_true, n_pred)

    def _single(thr):
        ok = pair_scores >= thr
        # whether a pair without overlap (score 0) passes the threshold too
        zero_ok = bool((np.zeros(1, np.float32) >= thr)[0])
        not_trivial = n_matched > 0 and (zero_ok or bool(ok.any()))
        ok_rows, ok_cols = rows[ok], cols[ok]
        if (
            not (report_matches or zero_ok)
            and np.unique(ok_rows).size == ok_rows.size
            and np.unique(ok_cols).size == ok_cols.size
        ):
            # No object is in two passing pairs, so the passing pairs are the matched
            # pairs of every optimal matching below: one pair less costs 1, more than
            # the scores can win back. No (n_true, n_pred) table is needed.
            tp = np.count_nonzero(ok) if not_trivial else 0
            sum_matched_score = np.sum(pair_scores[ok]) if tp else 0.0
        elif not_trivial:
            scores = np.zeros((n_true, n_pred), np.float32)
            scores[rows, cols] = pair_scores
            # compute optimal matching with scores as tie-breaker
            costs = -(scores >= thr).astype(float) - scores / (2 * n_matched)
            true_ind, pred_ind = linear_sum_assignment(costs)
            assert n_matched == len(true_ind) == len(pred_ind)
            match_ok = scores[true_ind, pred_ind] >= thr
            tp = np.count_nonzero(match_ok)
            sum_matched_score = np.sum(scores[true_ind, pred_ind][match_ok])
        else:
            tp = 0
            sum_matched_score = 0.0
        stats_dict = _match_stats(criterion, thr, n_true, n_pred, tp)
        stats_dict.update(
            mean_true_score=_safe_divide(sum_matched_score, n_true),
            mean_matched_score=_safe_divide(sum_matched_score, tp),
            panoptic_quality=_safe_divide(
                sum_matched_score, tp + stats_dict["fp"] / 2 + stats_dict["fn"] / 2
            ),
        )
        if report_matches:
            if not_trivial:
                stats_dict.update(
                    # int() to be json serializable
                    matched_pairs=tuple(
                        (int(true_ids[i]), int(pred_ids[j])) for i, j in zip(true_ind, pred_ind)
                    ),
                    matched_scores=tuple(scores[true_ind, pred_ind]),
                    matched_tps=tuple(map(int, np.flatnonzero(match_ok))),
                    # index 0 is the background, as in a sequential relabeling
                    pred_ids=(pred_ids.dtype.type(0), *pred_ids),
                    gt_ids=(true_ids.dtype.type(0), *true_ids),
                )
            else:
                stats_dict.update(
                    matched_pairs=(),
                    matched_scores=(),
                    matched_tps=(),
                    pred_ids=(),
                    gt_ids=(),
                )
        return stats_dict

    return _single(thresh) if np.isscalar(thresh) else tuple(map(_single, thresh))


def instance_matching_simple(y_true, y_pred, thresh=0.5, criterion="iou"):
    """Count every passing pair, even when an object matches more than once."""
    thresh = float(thresh)
    true_ids, pred_ids, _, _, scores = _matching_scores(y_true, y_pred, criterion)
    n_true, n_pred = len(true_ids), len(pred_ids)
    if (np.zeros(1, np.float32) >= thresh)[0]:
        tp = np.intp(n_true * n_pred)
    else:
        tp = np.sum(scores >= thresh)
    return _match_stats(criterion, thresh, n_true, n_pred, tp)
