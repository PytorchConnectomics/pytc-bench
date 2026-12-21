"""Content hashes are portable. HDF5 file bytes can vary with h5py/HDF5
versions, so file hashes are recorded in the local manifest only.
"""

from hashlib import sha256
from math import prod
from pathlib import Path

import h5py
import numpy as np

SLAB_BYTES = 256 * 1024**2


def file_sha256(path: Path) -> str:
    digest = sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _update_array(digest, array, visit=None):
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    if not array.size:
        return
    if isinstance(array, np.ndarray) and visit is None:
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
        return
    if not array.ndim:
        digest.update(array[()].tobytes())
        return
    depth = max(1, SLAB_BYTES // (prod(array.shape[1:]) * array.dtype.itemsize))
    for start in range(0, array.shape[0], depth):
        slab = np.ascontiguousarray(array[start : start + depth])
        if visit is not None:
            visit(start, slab)
        digest.update(memoryview(slab).cast("B"))
        del slab


def array_sha256(array: np.ndarray | h5py.Dataset, *, visit=None) -> str:
    """Hash dtype.str, ASCII tuple shape and C-order bytes, optionally visiting each slab."""
    digest = sha256()
    _update_array(digest, array, visit)
    return digest.hexdigest()


def skeleton_sha256(skeletons: dict[int, tuple[np.ndarray, np.ndarray]]) -> str:
    """Hash ASCII pytc-bench.skeleton/1 then, in ascending numeric ID order,
    each decimal ASCII ID and its int64 vertices then edges, each encoded as
    dtype.str, ASCII tuple shape and C-order bytes as in array_sha256.
    """
    digest = sha256(b"pytc-bench.skeleton/1")
    for identifier, (vertices, edges) in sorted(skeletons.items()):
        digest.update(str(identifier).encode("ascii"))
        for array in (vertices, edges):
            _update_array(digest, np.asarray(array, dtype="<i8"))
    return digest.hexdigest()
