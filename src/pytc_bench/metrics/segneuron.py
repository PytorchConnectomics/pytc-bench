"""SegNeuron scores from PyTC scripts/evaluate_emneuron.py::scores
at 1598f3a19f89f9ffd95bd5f063534959cb026a5d.
"""

import numpy as np


def are_vi(gt: np.ndarray, seg: np.ndarray) -> dict[str, float]:
    """Adapted Rand error and VI in bits, ignoring nonpositive GT labels."""
    if gt.shape != seg.shape:
        raise ValueError("Ground truth and prediction shapes must match")
    fg = gt > 0
    n = float(fg.sum())
    if not n:
        raise ValueError("No ground truth foreground")
    _, gi = np.unique(gt[fg], return_inverse=True)
    _, si = np.unique(seg[fg], return_inverse=True)
    _, nij = np.unique(gi.astype(np.int64) * (int(si.max()) + 1) + si, return_counts=True)
    a = np.bincount(gi).astype(np.float64)
    b = np.bincount(si).astype(np.float64)
    nij = nij.astype(np.float64)
    sum_p2 = (nij**2).sum() - n
    gt_pairs = (a**2).sum() - n
    seg_pairs = (b**2).sum() - n
    if not gt_pairs or not seg_pairs or not sum_p2:
        raise ValueError("Undefined adapted Rand score (zero denominator)")
    precision = sum_p2 / gt_pairs
    recall = sum_p2 / seg_pairs
    pij, pa, pb = nij / n, a / n, b / n
    h_joint = -(pij * np.log2(pij)).sum()
    h_gt = -(pa * np.log2(pa)).sum()
    h_seg = -(pb * np.log2(pb)).sum()
    vi = 2 * h_joint - h_gt - h_seg
    return {
        "vi": float(vi),
        "vi_split": float(h_joint - h_gt),
        "vi_merge": float(h_joint - h_seg),
        "are": float(1.0 - 2.0 * precision * recall / (precision + recall)),
        "are_precision": float(precision),
        "are_recall": float(recall),
        "vi_old": float(vi * n / gt.size),
        "gt_fg_frac": n / gt.size,
    }
