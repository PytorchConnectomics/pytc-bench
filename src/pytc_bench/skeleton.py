"""Canonical skeletons. Vertices are dataset-grid ZYX voxels at mip 0.

Offsets apply only when indexing a local prediction. The export and LUT order
always use the original, unscaled vertices, even for physical edge lengths.
"""

import io
import pickle
import pickletools
from collections import defaultdict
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


class _GraphUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("networkx.classes.graph", "Graph"):
            from networkx import Graph

            return Graph
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "_reconstruct":
            try:
                from numpy._core.multiarray import _reconstruct
            except ImportError:  # NumPy 1
                from numpy.core.multiarray import _reconstruct

            return _reconstruct
        raise pickle.UnpicklingError(f"Disallowed pickle global {module}.{name}")


def read_networkx_pickle(path: str | Path):
    """Read a pinned NISB Graph with no extension registry or persistent references."""
    from networkx import Graph

    data = Path(path).read_bytes()
    forbidden = {"EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID", "INST", "OBJ"}
    try:
        for op, _, pos in pickletools.genops(data):
            if op.name in forbidden:
                raise pickle.UnpicklingError(f"Disallowed pickle opcode {op.name}")
            if op.name == "STOP" and pos + 1 != len(data):
                raise pickle.UnpicklingError("Trailing bytes after pickle STOP")
    except (ValueError, IndexError, OverflowError) as exc:
        raise pickle.UnpicklingError("Malformed skeleton pickle") from exc
    graph = _GraphUnpickler(io.BytesIO(data)).load()
    if type(graph) is not Graph or graph.graph != {}:
        raise pickle.UnpicklingError("Expected a NetworkX Graph with empty graph attributes")
    return graph


def networkx_to_skeletons(graph, position="index_position", order="xyz") -> Skeletons:
    """Group NISB nodes by GT id, keeping grid coordinates in canonical ZYX order."""
    if sorted(order) != list("xyz"):
        raise ValueError("Expected a permutation of xyz")
    axes = [order.index(axis) for axis in "zyx"]
    spacing = np.array([20 if axis == "z" else 9 for axis in order])
    groups = defaultdict(list)
    for key, attrs in graph.nodes(data=True):
        identifier = attrs.get("id")
        if (
            not isinstance(identifier, (int, np.integer))
            or isinstance(identifier, bool)
            or identifier < 0
        ):
            raise ValueError(f"Node {key}: expected a nonnegative integer id")
        groups[int(identifier)].append(key)
    if not groups:
        raise ValueError("Empty NISB skeleton")

    local = {}
    vertices = {}
    edges = defaultdict(list)
    for identifier, keys in sorted(groups.items()):
        keys.sort()
        coords = np.empty((len(keys), 3), dtype=np.int64)
        nm_rows, nm_coords = [], []
        for i, key in enumerate(keys):
            attrs = graph.nodes[key]
            xyz = np.asarray(attrs.get(position))
            if (
                xyz.shape != (3,)
                or xyz.dtype.kind not in "iu"
                or any(int(v) < 0 or int(v) > np.iinfo(np.int64).max for v in xyz)
            ):
                raise ValueError(f"Node {key}: invalid {position}")
            coords[i] = xyz
            local[key] = i
            if "nm_position" in attrs:
                nm_rows.append(i)
                nm_coords.append(attrs["nm_position"])
        if nm_rows:
            nm = np.asarray(nm_coords)
            expected = (coords[nm_rows] + 0.5) * spacing
            if (
                nm.shape != expected.shape
                or nm.dtype.kind not in "iuf"
                or not np.allclose(nm, expected, rtol=0, atol=1e-3)
            ):
                raise ValueError(f"Skeleton {identifier}: inconsistent nm_position")
        vertices[identifier] = coords[:, axes]
    for a, b in graph.edges:
        identifier = graph.nodes[a]["id"]
        if a == b or identifier != graph.nodes[b]["id"]:
            raise ValueError(f"Self-loop or cross-id edge {a!r}-{b!r}")
        edges[identifier].append((local[a], local[b]))
    return {
        key: (coords, np.asarray(edges[key], dtype=np.int64).reshape(-1, 2))
        for key, coords in vertices.items()
    }
