import runpy
from pathlib import Path

import h5py
import numpy as np
import pytest

from pytc_bench.hashing import skeleton_sha256
from pytc_bench.skeleton import read_skeletons, skeleton_graph, write_skeletons


def _skeletons():
    return {
        10: (np.array([[11, 22, 33], [11, 23, 33]]), np.array([[0, 1]])),
        2: (np.array([[10, 20, 30], [11, 20, 30]]), np.array([[0, 1]])),
    }


def test_roundtrip_and_hash(tmp_path):
    path = tmp_path / "skeleton.h5"
    original = _skeletons()
    write_skeletons(path, original)
    actual = read_skeletons(path)
    assert sorted(actual) == [2, 10]
    for key in actual:
        for array, expected in zip(actual[key], original[key]):
            assert array.dtype == np.int64
            np.testing.assert_array_equal(array, expected)
    digest = skeleton_sha256(original)
    assert digest == skeleton_sha256(actual) == skeleton_sha256(dict(reversed(original.items())))
    actual[10][0][0, 0] += 1
    assert digest != skeleton_sha256(actual)
    actual[10][0][0, 0] -= 1
    actual[2][1][:] = [1, 0]
    assert digest != skeleton_sha256(actual)
    assert digest != skeleton_sha256({1: original[2], 10: original[10]})


@pytest.mark.parametrize(
    "key,invalid",
    [
        ("vertices", np.array([[1, 2], [3, 4]])),
        ("vertices", np.array([[-1, 2, 0], [1, 2, 1]])),
        ("vertices", np.ones((2, 3), dtype=float)),
        ("edges", np.array([[0, 1, 1]])),
        ("edges", np.array([[0, 2]])),
        ("edges", np.array([[-1, 1]])),
    ],
)
def test_invalid_skeleton(tmp_path, key, invalid):
    path = tmp_path / "invalid.h5"
    write_skeletons(path, _skeletons())
    with h5py.File(path, "r+") as out:
        del out[f"2/{key}"]
        out[f"2/{key}"] = invalid
    with pytest.raises(ValueError, match=key):
        read_skeletons(path)


def test_order_and_units(tmp_path):
    pytest.importorskip("em_erl")
    path = tmp_path / "skeleton.h5"
    # Lexical HDF5 iteration gives 10 before 2.
    write_skeletons(path, _skeletons())
    skeletons = read_skeletons(path)
    for unit, lengths in (("voxel", [1, 1]), ("nm", [20, 9])):
        graph, nodes, ids = skeleton_graph(skeletons, unit, {"x": 9, "y": 9, "z": 20})
        np.testing.assert_array_equal(graph.edge_len, lengths)
        np.testing.assert_array_equal(ids, [2, 2, 10, 10])
        expected = np.concatenate([skeletons[key][0] for key in (2, 10)])
        np.testing.assert_array_equal(nodes, expected)


@pytest.mark.parametrize("name", ["valid_12_skeletons.h5", "test_50_skeletons.h5"])
def test_j0126_node_parity(inputs, parity_module, require_parity, name):
    parity_module("em_erl")
    root = Path(parity_module("connectomics").__file__).resolve().parents[1]
    script = root / "scripts/evaluate_j0126.py"
    path = inputs / "zebrafinch" / name
    require_parity(path.is_file() and script.is_file(), f"Need {path} and {script}")
    reference, xyz = runpy.run_path(str(script))["_load_graph"](path)
    graph, zyx, ids = skeleton_graph(read_skeletons(path))
    np.testing.assert_array_equal(zyx, xyz[:, ::-1])
    np.testing.assert_array_equal(graph.skeleton_id, reference.skeleton_id)
    np.testing.assert_array_equal(ids, reference.skeleton_id[reference.node_skeleton_index])
