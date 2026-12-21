import itertools
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from pytc_bench.hashing import array_sha256, file_sha256
from pytc_bench.layout import field_path

SHAPE = (100, 1024, 1024)


def test_discovery_json(cli):
    cards = json.loads(cli("--json", "list"))
    assert json.loads(cli("list", "--json")) == cards
    assert len(cards) == 4
    assert json.loads(cli("info", "snemi", "--json"))["status"] == "ready"
    assert (
        json.loads(cli("check"))
        == json.loads(cli("check", "--json"))
        == {"ok": True, "cards": [c["id"] for c in cards]}
    )


def test_path(prepared, cli):
    assert cli("path", "tiny", "train") == str(field_path(prepared, "train"))
    result = cli("--json", "path", "tiny", "train", "--field", "label")
    assert json.loads(result)["path"] == str(field_path(prepared, "train", "label"))


@pytest.mark.parametrize("custom", [False, True])
def test_persist_receipt(cli, prepared, tmp_path, cache, custom):
    args = ["eval", "tiny", "--split", "train", "--pred", field_path(prepared, "train", "label")]
    target = tmp_path / "results" / "explicit.json"
    if custom:
        args += ["--out", target]
    out = Path(cli(*args))
    if custom:
        assert out == target and not (cache / "receipts").exists()
    else:
        assert out.parent == cache / "receipts"
        assert out.name.startswith("tiny-v1-train-center-")
    receipt = json.loads(out.read_text())
    assert {
        "pytc_bench_version",
        "pytc_bench_git",
        "utc",
        "pred_file_sha256",
        "gt_file_sha256",
        "pred_array_sha256",
        "gt_array_sha256",
    } <= receipt.keys()
    assert receipt["metrics"]["adapted_rand_error"] == 0.0


def test_json_receipt(cli, prepared):
    pred = field_path(prepared, "train", "label")
    result = json.loads(
        cli("--json", "eval", "tiny", "--split", "train", "--pred", pred, "--region", "full")
    )
    assert result["region"] == "full" and result["zyx_slice"] is None
    path = Path(result.pop("receipt_path"))
    assert result == json.loads(path.read_text())


def test_heldout_draft_and_usage(cli, tmp_path, cache, tiny, monkeypatch):
    pred = tmp_path / "pred.h5"
    with h5py.File(pred, "w") as f:
        f.create_dataset("main", shape=SHAPE, dtype=np.uint32)
    error = cli("eval", "snemi", "--split", "test", "--pred", pred, "--json", code=3)
    assert json.loads(error)["error"]["type"] == "PolicyError"
    assert not (cache / "receipts").exists()
    draft = tmp_path / "emneuron"
    draft.mkdir()
    raw = dict(tiny.to_dict(), id="emneuron", status="draft")
    (draft / "card.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("PYTC_BENCH_CARDS", str(tmp_path))
    assert json.loads(cli("--json", "fetch", "emneuron", code=3))["error"]["type"] == "PolicyError"
    error = cli("eval", "snemi", "--split", "train", "--json", code=2)
    assert json.loads(error)["error"]["type"] == "UsageError"


@pytest.mark.parametrize("shape,dtype", [((2, 3, 4), np.uint32), (SHAPE, np.float32)])
def test_invalid_submission(cli, tmp_path, shape, dtype):
    pred = tmp_path / "pred.h5"
    out = tmp_path / "test-input.h5"
    with h5py.File(pred, "w") as f:
        f.create_dataset("main", shape=shape, dtype=dtype)
    cli("pack-submission", "snemi", "--pred", pred, "--out", out, code=1)
    assert not out.exists()


def test_pack_full_submission(cli, tmp_path):
    pred = tmp_path / "pred.h5"
    out = tmp_path / "test-input.h5"
    data = np.arange(np.prod(SHAPE), dtype=np.uint32).reshape(SHAPE)
    points = list(itertools.product((0, -1), repeat=3))
    for axis in range(3):
        for boundary in (0, -1):
            center = [n // 2 for n in SHAPE]
            center[axis] = boundary
            points.append(tuple(center))
    for i, point in enumerate(points):
        data[point] = 4_000_000_000 + i
    with h5py.File(pred, "w") as f:
        f["instances"] = data
    result = json.loads(
        cli(
            "pack-submission",
            "snemi",
            "--pred",
            pred,
            "--pred-key",
            "instances",
            "--out",
            out,
            "--json",
        )
    )
    assert result["file_sha256"] == file_sha256(out)
    assert result["array_sha256"] == array_sha256(data)
    assert result["shape"] == list(SHAPE) and result["dtype"] == "uint32"
    assert result["path"] == str(out) and result["evaluator"].endswith("/snemi3d-gc")
    with h5py.File(out) as f:
        assert list(f) == ["main"]
        assert f["main"].shape == SHAPE
        assert f["main"].dtype == data.dtype
        assert np.array_equal(f["main"][()], data)
