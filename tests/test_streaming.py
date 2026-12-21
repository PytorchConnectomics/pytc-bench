import h5py
import numpy as np
import pytest

from pytc_bench import hashing
from pytc_bench.evaluate import _sample_prediction
from pytc_bench.submission import open_prediction


@pytest.mark.parametrize("dtype", ["uint8", "uint16", ">i4", "float32"])
def test_stream_hash(tmp_path, monkeypatch, dtype):
    data = np.arange(7 * 5 * 3).reshape(7, 5, 3).astype(dtype)[:, ::-1]
    monkeypatch.setattr(hashing, "SLAB_BYTES", data[0].nbytes * 2 + 1)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        ds = f.create_dataset("main", data=data, chunks=(3, 2, 2))
        starts = []
        digest = hashing.array_sha256(ds, visit=lambda i, slab: starts.append((i, len(slab))))
        assert digest == hashing.array_sha256(data) == hashing.array_sha256(ds)
        assert starts == [(0, 2), (2, 2), (4, 2), (6, 1)]


def test_sample_boundaries(tmp_path, monkeypatch):
    data = np.arange(7 * 5 * 3, dtype=np.int32).reshape(7, 5, 3)
    nodes = np.array([[6, 4, 2], [2, 2, 2], [0, 0, 0], [1, 4, 2], [2, 0, 0]])
    monkeypatch.setattr(hashing, "SLAB_BYTES", data[0].nbytes * 2)
    path = tmp_path / "pred.h5"
    with h5py.File(path, "w") as f:
        f["a"] = data
    with open_prediction(path, "a", list(data.shape)) as ds:
        lut, digest = _sample_prediction(ds, nodes)
        np.testing.assert_array_equal(lut, data[tuple(nodes.T)])
        assert digest == hashing.array_sha256(data)
    assert not ds.id.valid
    with h5py.File(path, "r+") as f:
        f["a"][5, 3, 2] = -1  # No nodes are sampled from this slab.
        with pytest.raises(ValueError, match="nonnegative"):
            _sample_prediction(f["a"], nodes)
