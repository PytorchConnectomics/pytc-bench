import copyreg
import json
import os
import pickle

import h5py
import numpy as np
import pytest

from pytc_bench.card import get_card
from pytc_bench.datasets.nisb_base.prepare import _read_zarr_v2, prepare
from pytc_bench.objects import ObjectStore
from pytc_bench.skeleton import networkx_to_skeletons, read_networkx_pickle, read_skeletons


def test_nisb_card():
    card = get_card("nisb_base")
    assert card.license == "CC-BY-SA-4.0"
    assert card.eval.nerl.merge_thresholds == [0] and card.eval.nerl.length_unit == "nm"
    assert card.splits["train"].volumes == [f"seed{i}" for i in range(5)]
    assert card.splits["val"].volumes == ["seed100"] and card.splits["val"].role == "tune"
    assert card.splits["test"].volumes == ["seed101"]
    assert len(card.sources) == 7
    for src in card.sources:
        assert src.url == "https://s3.nexus.mpcdf.mpg.de/nisb/" + src.name.replace("-", "/") + "/"
        assert (src.objects == "FILL:") == (card.status == "draft")


def graph():
    nx = pytest.importorskip("networkx")
    g = nx.Graph()
    for key, identifier in ((4, 7), (2, 7), (1, 9)):
        xyz = np.array([key, 3, 2], dtype=np.int64)
        g.add_node(
            key,
            id=identifier,
            index_position=xyz,
            nm_position=((xyz + 0.5) * [9, 9, 20]).astype(np.float32),
        )
    g.add_edge(2, 4)
    return g


def test_pickle_to_skeletons(tmp_path):
    path = tmp_path / "skeleton.pkl"
    path.write_bytes(pickle.dumps(graph(), protocol=4))
    skeletons = networkx_to_skeletons(read_networkx_pickle(path))
    assert list(skeletons) == [7, 9]
    np.testing.assert_array_equal(skeletons[7][0], [[2, 3, 2], [2, 3, 4]])
    np.testing.assert_array_equal(skeletons[7][1], [[1, 0]])
    assert skeletons[9][1].shape == (0, 2)


@pytest.mark.parametrize(
    "change",
    [
        lambda g: g.add_edge(1, 2),
        lambda g: g.add_edge(2, 2),
        lambda g: g.nodes[1].update(index_position=[1.1, 2, 3]),
        lambda g: g.nodes[1].update(index_position=[-1, 2, 3]),
        lambda g: g.nodes[1].update(id=-2),
        lambda g: g.nodes[1].update(id=True),
        lambda g: g.nodes[1].update(nm_position=[13.51, 31.5, 50]),
    ],
)
def test_invalid_nodes_and_edges(change):
    g = graph()
    change(g)
    with pytest.raises(ValueError):
        networkx_to_skeletons(g)


@pytest.mark.parametrize(
    "data",
    [
        pickle.dumps(os.system),
        pickle.dumps(eval),
        pickle.dumps({}),
        b"\xff.",
        b"(ibuiltins\nlist\n.",
        b"(cbuiltins\nlist\no.",
        b"NQ.",
        b"Pidentifier\n.",
        b"\x83\x01\x00.",
        b"\x84\x01\x00\x00\x00.",
    ],
)
def test_disallowed_pickle(data, tmp_path):
    pytest.importorskip("networkx")
    path = tmp_path / "graph.pkl"
    path.write_bytes(data)
    with pytest.raises(pickle.UnpicklingError):
        read_networkx_pickle(path)


def test_pickle_graph_attributes_and_trailing_bytes(tmp_path):
    g = graph()
    path = tmp_path / "graph.pkl"
    path.write_bytes(pickle.dumps(g, protocol=4) + b"trailing")
    with pytest.raises(pickle.UnpicklingError, match="Trailing"):
        read_networkx_pickle(path)
    g.graph["unexpected"] = 1
    path.write_bytes(pickle.dumps(g, protocol=4))
    with pytest.raises(pickle.UnpicklingError, match="attributes"):
        read_networkx_pickle(path)


def test_cached_extension_rejected(tmp_path):
    pytest.importorskip("networkx")
    code = next(i for i in range(1, 256) if i not in copyreg._inverted_registry)
    cache = copyreg._extension_cache.copy()
    copyreg.add_extension("builtins", "len", code)
    try:
        data = pickle.dumps(len, protocol=2)
        assert b"\x82" + bytes([code]) in data
        assert pickle.loads(data) is len
        assert copyreg._extension_cache[code] is len
        path = tmp_path / "ext.pkl"
        path.write_bytes(data)
        with pytest.raises(pickle.UnpicklingError, match="EXT1"):
            read_networkx_pickle(path)
    finally:
        copyreg.remove_extension("builtins", "len", code)
        copyreg._extension_cache.clear()
        copyreg._extension_cache.update(cache)


@pytest.fixture
def zarr_store(tmp_path):
    blosc = pytest.importorskip("numcodecs").Blosc(cname="lz4")
    root = tmp_path / "objects"
    arrays, keys = {}, set()
    for name, dtype in (("img", "|u1"), ("seg", "<u2")):
        folder = root / "data.zarr" / name
        folder.mkdir(parents=True)
        channel = [1] if name == "img" else []
        shape = [5, 7, 9]
        meta = {
            "zarr_format": 2,
            "order": "C",
            "filters": None,
            "compressor": blosc.get_config(),
            "dtype": dtype,
            "fill_value": 17,
            "shape": shape + channel,
            "chunks": [4, 4, 4] + channel,
        }
        (folder / ".zarray").write_text(json.dumps(meta))
        keys.add(f"data.zarr/{name}/.zarray")
        original = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
        for i, j, k in np.ndindex((2, 2, 3)):
            piece = original[i * 4 : i * 4 + 4, j * 4 : j * 4 + 4, k * 4 : k * 4 + 4]
            padded = np.full((4, 4, 4), 99, dtype=dtype)
            padded[tuple(slice(s) for s in piece.shape)] = piece
            key = f"data.zarr/{name}/{i}.{j}.{k}" + (".0" if channel else "")
            (root / key).write_bytes(blosc.encode(padded))
            if (i, j, k) == (0, 1, 1):
                # An unlisted on-disk chunk must never replace the fill value.
                piece[:] = 17
            else:
                keys.add(key)
        arrays[name] = original.transpose(2, 1, 0)
    return root, keys, arrays


@pytest.mark.parametrize(
    "seed,has_skeleton",
    [("train-seed0", True), ("train-seed1", False), ("val-seed100", True), ("test-seed101", True)],
)
def test_prepare(zarr_store, tmp_path, seed, has_skeleton):
    root, keys, arrays = zarr_store
    if has_skeleton:
        keys.add("skeleton.pkl")
        (root / "skeleton.pkl").write_bytes(pickle.dumps(graph(), protocol=4))
    prepare({"base-" + seed: ObjectStore(root, frozenset(keys))}, tmp_path)
    folder = tmp_path / seed.split("-")[1]
    for name, field in (("img", "image"), ("seg", "label")):
        with h5py.File(folder / f"{field}.h5") as src:
            ds = src["main"]
            assert ds.chunks == (9, 7, 5) and ds.compression == "lzf"
            assert ds.dtype == arrays[name].dtype
            np.testing.assert_array_equal(ds[()], arrays[name])
    skeleton = folder / "skeleton.h5"
    assert skeleton.exists() == has_skeleton
    if has_skeleton:
        assert set(read_skeletons(skeleton)) == {7, 9}


@pytest.mark.parametrize("seed", ["val-seed100", "test-seed101"])
def test_missing_required_graph(zarr_store, tmp_path, seed):
    root, keys, _ = zarr_store
    with pytest.raises(ValueError, match="skeleton.pkl"):
        prepare({"base-" + seed: ObjectStore(root, frozenset(keys))}, tmp_path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("order", "F"),
        ("dtype", "|u2"),
        ("filters", []),
        ("compressor", {"id": "gzip"}),
        ("chunks", [4, 4, 3, 1]),
        ("shape", [5, 7, 9, 2]),
        ("zarr_format", 3),
        ("dimension_separator", "/"),
    ],
)
def test_bad_metadata(zarr_store, field, value):
    root, keys, _ = zarr_store
    path = root / "data.zarr/img/.zarray"
    meta = json.loads(path.read_text())
    meta[field] = value
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=".zarray"):
        _read_zarr_v2(ObjectStore(root, frozenset(keys)), "img")


def test_bad_chunk_size(zarr_store):
    root, keys, _ = zarr_store
    blosc = pytest.importorskip("numcodecs").Blosc()
    (root / "data.zarr/seg/0.0.0").write_bytes(blosc.encode(b"abc"))
    _, _, slabs = _read_zarr_v2(ObjectStore(root, frozenset(keys)), "seg")
    with pytest.raises(ValueError, match="decoded bytes"):
        next(slabs)
