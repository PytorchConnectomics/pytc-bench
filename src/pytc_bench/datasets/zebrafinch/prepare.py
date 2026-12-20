"""Prepare padded j0126 training pairs and public mip-0 skeletons."""

import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np

from ...skeleton import read_skeletons, write_skeletons

_CUBE = re.compile(r"im_raw_4-32-32/im_(z(\d+)-(\d+)_y(\d+)-(\d+)_x(\d+)-(\d+))\.h5")
_PADDING = (4, 32, 32)


def _read(archive, name):
    with h5py.File(io.BytesIO(archive.read(name)), "r") as src:
        return src["main"][()]


def _prepare_cube(archive, match, tmp_dir):
    cube, *bounds = match.groups()
    start = tuple(map(int, bounds[::2]))
    stop = tuple(map(int, bounds[1::2]))
    shape = tuple(b - a for a, b in zip(start, stop))
    padded = tuple(n + 2 * p for n, p in zip(shape, _PADDING))
    inner = tuple(slice(p, -p) for p in _PADDING)

    image = _read(archive, match[0])
    raw = _read(archive, f"im_raw/im_{cube}.h5")
    if raw.shape != shape or image.shape != padded or image.dtype != np.uint8:
        raise ValueError("image shape, bounding box or dtype mismatch")
    if not np.array_equal(image[inner], raw):
        raise ValueError("padded image interior differs from im_raw")

    label = _read(archive, f"seg_gt_4-32-32/gt_{cube}.h5")
    gt = _read(archive, f"seg_gt/gt_{cube}.h5")
    if gt.shape != shape or label.shape != padded or label.dtype != np.int32:
        raise ValueError("label shape, bounding box or dtype mismatch")
    limits = np.iinfo(np.int32)
    if gt.dtype.kind not in "iu" or gt.min() < limits.min or gt.max() > limits.max:
        raise ValueError("seg_gt does not fit int32")
    if not np.array_equal(label[inner].astype(np.int64), gt.astype(np.int64)):
        raise ValueError("padded label interior differs from seg_gt")
    if np.any(label[inner] == -1) or np.count_nonzero(label == -1) != label.size - gt.size:
        raise ValueError("expected -1 exactly in label padding")

    folder = tmp_dir / f"cube_{cube}"
    folder.mkdir(parents=True)
    for name, array in (("image", image), ("label", label)):
        with h5py.File(folder / f"{name}.h5", "w") as dest:
            dest.create_dataset("main", data=array, compression="lzf", track_times=False)
    meta = {
        "offset_zyx": [a - p for a, p in zip(start, _PADDING)],
        "ignore_value": {"label": -1},
    }
    (folder / "meta.json").write_text(json.dumps(meta) + "\n")


def prepare(sources: dict[str, Path], tmp_dir: Path) -> None:
    with ZipFile(sources["j0126-train-33vol.zip"]) as archive:
        cubes = [match for name in archive.namelist() if (match := _CUBE.fullmatch(name))]
        if len(cubes) != 33 or len({match[1] for match in cubes}) != 33:
            raise ValueError(f"Expected 33 unique training cubes, found {len(cubes)}")
        for match in cubes:
            try:
                _prepare_cube(archive, match, tmp_dir)
            except (KeyError, OSError, ValueError) as exc:
                raise ValueError(f"{match[1]}: {exc}") from exc

    for name, source in (("valid12", "valid_12_skeletons.h5"), ("test50", "test_50_skeletons.h5")):
        write_skeletons(tmp_dir / name / "skeleton.h5", read_skeletons(sources[source]))
