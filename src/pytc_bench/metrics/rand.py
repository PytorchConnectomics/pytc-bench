"""Adapted Rand error, as scored by the SNEMI3D Grand Challenge.

``_adapted_rand_20e8746`` is the verbatim ``adapted_rand`` from zudi-lin/pytorch_connectomics
20e8746a45881161a4614326c7e703b168034ba3:connectomics/utils/evaluate.py
(file SHA-256 9f2ab23e98db4014cdd95a2f14004ed0e46071b7f79e93fe2d7c87aa000f3bdf); only its name
differs. The public ``adapted_rand`` adds the two input guards that PyTC master later added
(PytorchConnectomics/pytorch_connectomics 82ad97d7, connectomics/metrics/segmentation_numpy.py):
equal shapes, and no integer overflow in ``max(label) + 1``. Scores of valid inputs are unchanged.
"""

import numpy as np
from scipy import sparse


def adapted_rand(seg, gt, all_stats=False):
    """Adapted Rand error of ``seg`` against ``gt`` (see ``_adapted_rand_20e8746``).

    Raises ``ValueError`` when the shapes differ. Integer label arrays whose maximum is their
    dtype's maximum are widened to int64 first, so ``max(label) + 1`` cannot wrap around.
    """
    seg = np.asarray(seg)
    gt = np.asarray(gt)
    if seg.shape != gt.shape:
        raise ValueError(
            f"seg and gt must have the same shape. Got seg.shape={seg.shape}, gt.shape={gt.shape}"
        )
    return _adapted_rand_20e8746(_widen_if_at_max(seg), _widen_if_at_max(gt), all_stats=all_stats)


def _widen_if_at_max(labels):
    small_int = np.issubdtype(labels.dtype, np.integer) and labels.dtype.itemsize < 8
    if small_int and labels.size and np.amax(labels) == np.iinfo(labels.dtype).max:
        return labels.astype(np.int64)
    return labels


def _adapted_rand_20e8746(seg, gt, all_stats=False):
    """Compute Adapted Rand error as defined by the SNEMI3D contest [1]

    Formula is given as 1 - the maximal F-score of the Rand index 
    (excluding the zero component of the original labels). Adapted 
    from the SNEMI3D MATLAB script, hence the strange style.

    Parameters
    ----------
    seg : np.ndarray
        the segmentation to score, where each value is the label at that point
    gt : np.ndarray, same shape as seg
        the groundtruth to score against, where each value is a label
    all_stats : boolean, optional
        whether to also return precision and recall as a 3-tuple with rand_error

    Returns
    -------
    are : float
        The adapted Rand error; equal to $1 - \frac{2pr}{p + r}$,
        where $p$ and $r$ are the precision and recall described below.
    prec : float, optional
        The adapted Rand precision. (Only returned when `all_stats` is ``True``.)
    rec : float, optional
        The adapted Rand recall.  (Only returned when `all_stats` is ``True``.)

    References
    ----------
    [1]: http://brainiac2.mit.edu/SNEMI3D/evaluation
    """
    # segA is truth, segB is query
    segA = np.ravel(gt)
    segB = np.ravel(seg)
    n = segA.size

    n_labels_A = np.amax(segA) + 1
    n_labels_B = np.amax(segB) + 1

    ones_data = np.ones(n, int)

    p_ij = sparse.csr_matrix(
        (ones_data, (segA[:], segB[:])), shape=(n_labels_A, n_labels_B))

    a = p_ij[1:n_labels_A, :]
    b = p_ij[1:n_labels_A, 1:n_labels_B]
    c = p_ij[1:n_labels_A, 0].todense()
    d = b.multiply(b)

    a_i = np.array(a.sum(1))
    b_i = np.array(b.sum(0))

    sumA = np.sum(a_i * a_i)
    sumB = np.sum(b_i * b_i) + (np.sum(c) / n)
    sumAB = np.sum(d) + (np.sum(c) / n)

    precision = sumAB / sumB
    recall = sumAB / sumA

    fScore = 2.0 * precision * recall / (precision + recall)
    are = 1.0 - fScore

    if all_stats:
        return (are, precision, recall)
    else:
        return are
