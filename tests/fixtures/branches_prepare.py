"""Local and remote versions of the same two anisotropic edges."""

import json
import os
from pathlib import Path

import h5py
import numpy as np

from pytc_bench.skeleton import write_skeletons


def prepare(sources, tmp_dir):
    if marker := os.getenv("BRANCHES_MARKER"):
        Path(marker).touch()
    labels = np.loadtxt(sources["labels.txt"], dtype=np.int32).reshape(3, 4, 5)
    skeletons = {
        10: (np.array([[11, 22, 33], [11, 23, 33]]), np.array([[0, 1]])),
        2: (np.array([[10, 20, 30], [11, 20, 30]]), np.array([[0, 1]])),
    }
    for volume in ("local", "outside", "public"):
        folder = tmp_dir / volume
        write_skeletons(folder / "skeleton.h5", skeletons)
        if volume == "public":
            continue
        with h5py.File(folder / "image.h5", "w") as dest:
            dest["main"] = labels.astype(np.uint8)
        with h5py.File(folder / "label.h5", "w") as dest:
            dest["main"] = labels
        meta = {
            "offset_zyx": [10 if volume == "local" else 11, 20, 30],
            "ignore_value": {"label": -1},
        }
        (folder / "meta.json").write_text(json.dumps(meta))
