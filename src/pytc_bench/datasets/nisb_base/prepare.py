"""Stream NISB v2 Zarr arrays from pinned object inventories."""

import json
import math
import re
from pathlib import Path

import h5py
import numpy as np

from ...objects import ObjectStore
from ...skeleton import networkx_to_skeletons, read_networkx_pickle, write_skeletons


def _read_zarr_v2(root: ObjectStore, name: str):
    """Return ZYX shape, dtype and an iterator of (z start, slab) pairs."""
    from numcodecs import Blosc

    prefix = f"data.zarr/{name}/"
    meta = json.loads(root.path(prefix + ".zarray").read_text())
    channel = name == "img"
    dtype = {"img": "|u1", "seg": "<u2"}[name]
    shape = meta.get("shape")
    chunks = meta.get("chunks")
    fill = meta.get("fill_value")
    if not (
        meta.get("zarr_format") == 2
        and meta.get("order") == "C"
        and "filters" in meta
        and meta["filters"] is None
        and isinstance(meta.get("compressor"), dict)
        and meta["compressor"].get("id") == "blosc"
        and meta.get("dimension_separator", ".") == "."
        and meta.get("dtype") == dtype
        and isinstance(shape, list)
        and isinstance(chunks, list)
        and len(shape) == len(chunks) == (4 if channel else 3)
        and all(type(n) is int and n > 0 for n in shape + chunks)
        and (not channel or shape[3] == chunks[3] == 1)
        and chunks[0] == chunks[1] == chunks[2]
        and type(fill) is int
        and 0 <= fill <= np.iinfo(dtype).max
    ):
        raise ValueError(f"{prefix}: unsupported .zarray metadata")

    x, y, z = shape[:3]
    c = chunks[0]
    codec = Blosc()
    expected = math.prod(chunks) * np.dtype(dtype).itemsize

    def slabs():
        for z0 in range(0, z, c):
            dz = min(c, z - z0)
            slab = np.full((dz, y, x), fill, dtype=dtype)
            for x0 in range(0, x, c):
                for y0 in range(0, y, c):
                    key = f"{prefix}{x0 // c}.{y0 // c}.{z0 // c}" + (".0" if channel else "")
                    if key not in root:
                        continue
                    data = codec.decode(root.path(key).read_bytes())
                    if len(data) != expected:
                        raise ValueError(
                            f"{key}: expected {expected} decoded bytes, got {len(data)}"
                        )
                    # The image channel is a singleton, including at the padded edges.
                    chunk = np.frombuffer(data, dtype=dtype).reshape(c, c, c)
                    slab[:, y0 : y0 + c, x0 : x0 + c] = chunk[: x - x0, : y - y0, :dz].transpose(
                        2, 1, 0
                    )
            yield z0, slab
            del slab

    return (z, y, x), np.dtype(dtype), slabs()


def _write_array(path, store, name):
    shape, dtype, slabs = _read_zarr_v2(store, name)
    chunks = tuple(map(min, (64, 256, 256), shape))
    with h5py.File(path, "w") as dest:
        ds = dest.create_dataset(
            "main", shape=shape, dtype=dtype, compression="lzf", chunks=chunks, track_times=False
        )
        for start, slab in slabs:
            ds[start : start + len(slab)] = slab
            del slab
    return shape


def prepare(sources: dict[str, ObjectStore], tmp_dir: Path) -> None:
    for name, store in sources.items():
        match = re.fullmatch(r"base-(train|val|test)-(seed[0-9]+)", name)
        if not match:
            raise ValueError(f"Unknown NISB source {name}")
        split, seed = match.groups()
        if split != "train" and "skeleton.pkl" not in store:
            raise ValueError(f"{seed}: missing skeleton.pkl")
        folder = tmp_dir / seed
        folder.mkdir(parents=True)
        image = _write_array(folder / "image.h5", store, "img")
        label = _write_array(folder / "label.h5", store, "seg")
        if image != label:
            raise ValueError(f"{seed}: image and label shapes differ")
        if "skeleton.pkl" in store:
            graph = read_networkx_pickle(store.path("skeleton.pkl"))
            write_skeletons(folder / "skeleton.h5", networkx_to_skeletons(graph))
            del graph
