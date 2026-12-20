"""Content hashes are portable. HDF5 file bytes can vary with h5py/HDF5
versions, so file hashes are recorded in the local manifest only.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np


def file_sha256(path: Path) -> str:
    digest = sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _update_array(digest, array):
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    if array.size:
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))


def array_sha256(array: np.ndarray) -> str:
    """Hash dtype.str, ASCII tuple shape, then the raw C-order bytes."""
    digest = sha256()
    _update_array(digest, array)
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
