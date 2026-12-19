"""Preparation hook for the local tiny dataset."""

import os

import h5py
import numpy as np


def prepare(sources, tmp_dir):
    label = np.loadtxt(sources["labels.txt"], dtype=np.uint16).reshape(3, 4, 5)
    train = tmp_dir / "train"
    train.mkdir()
    for field, data in (("image", label.astype(np.uint8) * 10), ("label", label)):
        with h5py.File(train / f"{field}.h5", "w") as f:
            f.create_dataset("main", data=data, track_times=False)
        if os.environ.get("FAIL_PREPARE"):
            raise RuntimeError("injected prepare failure")
