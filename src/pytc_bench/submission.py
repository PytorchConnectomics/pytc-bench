"""Read integer segmentations and package full-volume HDF5 submissions."""

from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np

from .card import Card
from .hashing import array_sha256, file_sha256


@contextmanager
def open_prediction(path: str | Path, key: str, shape: list[int], *, role: str = "prediction"):
    with h5py.File(path, "r") as src:
        data = src[key]
        if not isinstance(data, h5py.Dataset) or list(data.shape) != shape:
            raise ValueError(f"Expected {role} shape {shape} under key {key!r}")
        if not np.issubdtype(data.dtype, np.integer):
            raise ValueError(f"Expected integer {role}, got {data.dtype}")
        yield data


def read_prediction(path: str | Path, key: str, shape: list[int]) -> np.ndarray:
    with open_prediction(path, key, shape) as data:
        return data[()]


def pack_submission(
    card: Card, pred_path: str | Path, out_path: str | Path, pred_key: str = "main"
) -> dict:
    card.require_ready()
    if card.heldout is None:
        raise ValueError(f"{card.id} has no submission format")
    spec = card.heldout.submission
    array = read_prediction(pred_path, pred_key, spec.shape)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as out:
        out.create_dataset(spec.key, data=array, track_times=False)
    return {
        "path": str(out_path),
        "file_sha256": file_sha256(out_path),
        "array_sha256": array_sha256(array),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "evaluator": card.heldout.evaluator,
    }
