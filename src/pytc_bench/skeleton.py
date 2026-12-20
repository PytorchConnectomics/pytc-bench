"""Canonical skeletons. Vertices are dataset-grid ZYX voxels at mip 0.

Offsets apply only when indexing a local prediction. The export and LUT order
always use the original, unscaled vertices, even for physical edge lengths.
"""

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

Skeletons = dict[int, tuple[np.ndarray, np.ndarray]]


def _validate(identifier, vertices, edges):
    for name, data, width in (("vertices", vertices, 3), ("edges", edges, 2)):
        if data.ndim != 2 or data.shape[1] != width or data.dtype.kind not in "iu":
            raise ValueError(f"{identifier}/{name}: expected an integer N x {width} array")
    if np.any(vertices < 0) or np.any(vertices > np.iinfo(np.int64).max):
        raise ValueError(f"{identifier}/vertices: expected nonnegative int64 coordinates")
    if np.any(edges < 0) or np.any(edges >= len(vertices)):
        raise ValueError(f"{identifier}/edges: index outside vertices")


def read_skeletons(path: str | Path) -> Skeletons:
    skeletons = {}
    with h5py.File(path, "r") as src:
        for name, group in src.items():
            identifier = int(name)
            if name != str(identifier) or not isinstance(group, h5py.Group):
                raise ValueError(f"{path}: expected decimal skeleton ID group, got {name!r}")
            arrays = []
            for key in ("vertices", "edges"):
                ds = group.get(key)
                if not isinstance(ds, h5py.Dataset) or ds.dtype != np.dtype("int64"):
                    raise ValueError(f"{path}: expected int64 dataset {name}/{key}")
                arrays.append(ds[()])
            _validate(identifier, *arrays)
            skeletons[identifier] = tuple(arrays)
    if not skeletons:
        raise ValueError(f"{path}: no skeletons")
    return skeletons


def write_skeletons(path: str | Path, skeletons: Skeletons) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as out:
        for identifier, (vertices, edges) in sorted(skeletons.items()):
            _validate(identifier, vertices, edges)
            group = out.create_group(str(identifier))
            for name, data in (("vertices", vertices), ("edges", edges)):
                group.create_dataset(name, data=data, dtype="int64", track_times=False)


def skeleton_graph(skeletons: Skeletons, length_unit: str = "voxel", voxel_size_nm=None):
    """Return the em_erl graph, voxel coordinates and original IDs in scoring order."""
    try:
        from em_erl import skel_to_erlgraph
    except ImportError as exc:
        raise ImportError("Skeleton scoring needs pip install 'pytc-bench[erl]'") from exc

    resolution = None
    if length_unit == "nm":
        if voxel_size_nm is None:
            raise ValueError("nm lengths require voxel_size_nm")
        # em_erl multiplies vertices by this vector elementwise, in input axis order.
        resolution = [voxel_size_nm[axis] for axis in "zyx"]
    elif length_unit != "voxel":
        raise ValueError(f"Unknown length unit {length_unit!r}")
    objects = {
        key: SimpleNamespace(vertices=vertices, edges=edges)
        for key, (vertices, edges) in sorted(skeletons.items())
    }
    graph = skel_to_erlgraph(objects, skeleton_resolution=resolution)
    if not graph.num_nodes:
        raise ValueError("No skeletons with edges")
    nodes = np.concatenate([objects[int(key)].vertices for key in graph.skeleton_id])
    if len(nodes) != graph.num_nodes:
        raise ValueError("Skeleton node order does not match the ERL graph")
    ids = np.asarray(graph.skeleton_id, dtype=np.int64)[graph.node_skeleton_index]
    return graph, nodes, ids
