"""Parity with PyTC 82ad97d7 and its tests/unit/test_skeleton_voi.py vectors."""

import pickle
import tempfile
from dataclasses import fields

import h5py
import numpy as np
import pytest

from pytc_bench.metrics import nerl


@pytest.fixture
def reference(parity_module):
    parity_module("em_erl")
    module = parity_module("connectomics.metrics.nerl")
    assert module.__all__ == nerl.__all__
    return module


def _assert_result(actual, expected):
    assert [f.name for f in fields(actual)] == [f.name for f in fields(expected)]
    for f in fields(expected):
        if f.name == "graph":
            for prop in fields(expected.graph):
                a = getattr(actual.graph, prop.name)
                b = getattr(expected.graph, prop.name)
                assert a.dtype == b.dtype
                np.testing.assert_array_equal(a, b, err_msg=prop.name)
        else:
            np.testing.assert_equal(
                getattr(actual, f.name), getattr(expected, f.name), err_msg=f.name
            )


@pytest.mark.parametrize("volume", ["vol_pred", "vol_gt"])
@pytest.mark.parametrize("workers", [1, 2])
def test_nerl_parity(reference, inputs, require_parity, volume, workers, tmp_path, monkeypatch):
    data = inputs / "em_erl/tests/data"
    graph = data / "gt_graph.npz"
    path = data / f"{volume}.h5"
    require_parity(path.exists() and graph.exists(), f"Missing fixtures under {data}")
    with h5py.File(path) as f:
        seg = f["main"][()]

    # Keep both adapters' parallel HDF5 scratch files inside pytest's temp root.
    create = tempfile.NamedTemporaryFile

    def temporary(*args, **kwargs):
        return create(*args, **{**kwargs, "dir": tmp_path})

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", temporary)
    kwargs = {"resolution": [30, 30, 30], "merge_threshold": 0, "num_workers": workers}
    actual = nerl.compute_nerl_score_details(seg, graph, **kwargs)
    expected = reference.compute_nerl_score_details(seg, graph, **kwargs)
    _assert_result(actual, expected)
    assert actual.num_skeletons == 2 and actual.gt_erl > 0
    assert not list(tmp_path.glob("nerl_*.h5"))


def test_networkx_and_cache(reference, parity_module, tmp_path, monkeypatch):
    nx = parity_module("networkx")
    skeleton = nx.Graph()
    seg = np.zeros((1, 1, 3, 4, 7), dtype=np.float32)
    for y in (1, 2):
        for x in range(1, 6):
            skeleton.add_node((x, y), id=10 * y, index_position=(x, y, 1))
            if x > 1:
                skeleton.add_edge((x - 1, y), (x, y))
            seg[0, 0, 1, y, x] = y + 10 * (x > 3)
    skeleton.edges[(1, 1), (2, 1)]["edge_length"] = 7.5
    # Independent pickle paths prevent one implementation from seeding the other's cache.
    paths = [tmp_path / f"{name}.pkl" for name in ("port", "pytc")]
    for path in paths:
        path.write_bytes(pickle.dumps(skeleton))

    def compute(module, path):
        return module.compute_nerl_score_details(
            seg,
            path,
            resolution=(20, 9, 9),
            merge_threshold=0,
            graph_options=module.NerlGraphOptions(prediction_position_order="zyx"),
        )

    actual = compute(nerl, paths[0])
    expected = compute(reference, paths[1])
    _assert_result(actual, expected)
    sidecar = tmp_path / "port.pkl.erl_cache.res20_9_9.npz"
    assert sidecar.exists()
    mtime = sidecar.stat().st_mtime_ns
    monkeypatch.setattr(pickle, "load", lambda *_: pytest.fail("pickle was reloaded"))
    _assert_result(compute(nerl, paths[0]), expected)
    _assert_result(compute(reference, paths[1]), expected)
    assert sidecar.stat().st_mtime_ns == mtime


@pytest.mark.parametrize(
    "gt, pred, split, merge",
    [
        ([1, 2, 3], [4, 5, 6], 0.0, 0.0),
        ([1, 1, 2, 2], [2, 2, 2, 2], 0.0, 1.0),
        ([2, 2, 2, 2], [1, 1, 2, 2], 1.0, 0.0),
        (
            [1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4],
            [3, 3, 3, 3, 4, 5, 6, 6, 5, 5, 5],
            0.6140806820148608,
            0.7272727272727271,
        ),
    ],
)
def test_funlib_vectors(gt, pred, split, merge):
    assert nerl.skeleton_voi(pred, gt) == pytest.approx((split, merge, split + merge), abs=1e-12)


def test_voi_background_and_shape():
    assert nerl.skeleton_voi([9, 4, 5, 6], [0, 1, 2, 3]) == nerl.skeleton_voi([4, 5, 6], [1, 2, 3])
    assert nerl.skeleton_voi([], []) == nerl.skeleton_voi([1, 2], [0, 0]) == (0, 0, 0)
    assert nerl.skeleton_voi([0, 1], [1, 1]) == (1, 0, 1)
    with pytest.raises(ValueError):
        nerl.skeleton_voi([1, 2, 3], [1, 2])
