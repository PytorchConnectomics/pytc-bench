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


def array_sha256(array: np.ndarray) -> str:
    """Hash dtype.str, ASCII tuple shape, then the raw C-order bytes."""
    digest = sha256(array.dtype.str.encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()
