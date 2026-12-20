import json
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from pytc_bench.card import get_card
from pytc_bench.evaluate import evaluate
from pytc_bench.fetch import fetch_dataset
from pytc_bench.hashing import array_sha256, file_sha256
from pytc_bench.layout import field_path
from pytc_bench.skeleton import read_skeletons, skeleton_graph


@pytest.fixture
def branches(tiny, local_source):
    pytest.importorskip("em_erl")
    card = get_card("branches")
    fetch_dataset(card, source_files={local_source.name: local_source})
    return card


def _write(path, data, key="main"):
    with h5py.File(path, "w") as f:
        f[key] = data
    return path


def test_nodes(branches, tmp_path, cli, cache):
    path = tmp_path / "nodes.h5"
    assert cli("nodes", "branches", "--split", "test", "--out", path) == str(path)
    _, nodes, ids = skeleton_graph(read_skeletons(field_path(branches, "public", "skeleton")))
    with h5py.File(path) as src:
        assert src.attrs["dataset"] == "branches" and src.attrs["split"] == "test"
        assert src.attrs["order"] == "pytc-bench.skeleton_graph/1"
        assert json.loads(src.attrs["voxel_size_nm"]) == branches.voxel_size_nm
        assert src["nodes_zyx"].dtype == src["node_skeleton_id"].dtype == np.int64
        np.testing.assert_array_equal(src["nodes_zyx"][()], nodes)
        np.testing.assert_array_equal(src["node_skeleton_id"][()], ids)
    assert not (cache / "receipts").exists()


def test_heldout_refused(tmp_path, cli):
    out = tmp_path / "nodes.h5"
    cli("nodes", "snemi", "--split", "test", "--out", out, code=3)
    assert not out.exists()
    cli("eval", "snemi", "--split", "test", "--pred-lut", out, "--final", code=3)


def test_nerl_lut_and_length_units(branches, tmp_path):
    import em_erl

    path = tmp_path / "lut.h5"
    lut = em_erl.save_node_segment_lut(path, [7, 7, 9, 9])
    for unit, gt in (("voxel", 1), ("nm", (20**2 + 9**2) / 29)):
        config = replace(branches.eval.nerl, length_unit=unit)
        card = replace(branches, eval=replace(branches.eval, nerl=config))
        receipt = evaluate(card, "tune", pred_lut=path)
        metrics = receipt["metrics"]
        assert receipt["length_unit"] == unit and receipt["merge_thresholds"] == [0, 5]
        assert receipt["pred_kind"] == "lut" and receipt["split_role"] == "tune"
        assert receipt["pred_file_sha256"] == file_sha256(path)
        assert receipt["pred_array_sha256"] == array_sha256(lut)
        assert receipt["gt_skeleton_sha256"] == {
            "local": card.volumes["local"].fields["skeleton"].skeleton_sha256
        }
        assert metrics["num_nodes"] == 4 and metrics["num_skeletons"] == 2
        assert metrics["node_coverage"] == 1
        for t in (0, 5):
            assert metrics[f"nerl_t{t}"] == 1
            assert metrics[f"pred_erl_t{t}"] == metrics[f"gt_erl_t{t}"] == pytest.approx(gt)
        assert metrics["voi_split"] == metrics["voi_merge"] == metrics["voi_sum"] == 0


def test_sample_volume_vs_lut(branches, cli, tmp_path):
    lut = np.array([7, 0, 9, 9], dtype=np.uint16)
    seg = np.zeros((3, 4, 5), dtype=np.int32)
    seg[0, 0, 0] = 7
    seg[1, 2:4, 3] = 9
    path = _write(tmp_path / "seg.h5", seg)
    table = _write(tmp_path / "lut.h5", lut, "segments")
    args = ["eval", "branches", "--split", "tune", "--json"]
    volume = json.loads(cli(*args, "--pred", path))
    sampled = json.loads(cli(*args, "--pred-lut", table, "--pred-key", "segments"))
    assert volume["pred_kind"] == "volume" and volume["pred_array_sha256"] == array_sha256(seg)
    assert sampled["pred_key"] == "segments" and sampled["pred_array_sha256"] == array_sha256(lut)
    assert sampled["metrics"] == volume["metrics"]
    assert sampled["metrics"]["node_coverage"] == 0.75
    assert sampled["metrics"]["voi_split"] == 0.5
    assert sampled["metrics"]["voi_merge"] == 0
    assert sampled["metrics"]["nerl_t0"] < 1 and sampled["metrics"]["nerl_t5"] < 1
    cli(*args, "--pred", path, "--pred-lut", table, code=2)
    cli(*args, "--pred", table, "--pred-key", "segments", code=1)
    split = ["eval", "branches", "--pred", path, "--json", "--split"]
    error = json.loads(cli(*split, "outside", code=1))["error"]
    assert "outside prediction bounds" in error["message"]
    error = json.loads(cli(*split, "test", "--final", code=1))["error"]
    assert "remote image: use pytc-bench nodes + --pred-lut" in error["message"]


@pytest.mark.parametrize("lut", [[1, 2], [[1, 1], [2, 2]], [1, -1, 2, 2], [1.0, 1, 2, 2]])
def test_invalid_lut(branches, tmp_path, cli, cache, lut):
    path = _write(tmp_path / "lut.h5", lut)
    cli("eval", "branches", "--split", "test", "--final", "--pred-lut", path, code=1)
    assert not (cache / "receipts").exists()


def test_final_ledger(branches, cache, cli, tmp_path):
    path = _write(tmp_path / "lut.h5", [1, 1, 2, 2])
    args = ["eval", "branches", "--split", "test", "--pred-lut", path, "--json"]
    assert "--final" in json.loads(cli(*args, code=3))["error"]["message"]
    assert not (cache / "receipts").exists()
    ledger = cache / "receipts/test-ledger.jsonl"
    for index, extra in enumerate(([], ["--out", tmp_path / "custom.json"]), 1):
        result = json.loads(cli(*args, "--final", *extra))
        entry = json.loads(ledger.read_text().splitlines()[index - 1])
        receipt_path = Path(result.pop("receipt_path"))
        assert json.loads(receipt_path.read_text()) == result
        assert result["test_ledger_index"] == index and result["split_role"] == "test"
        assert entry["receipt_path"] == str(receipt_path)
        for key in ("dataset", "split", "pred_file_sha256", "pred_array_sha256", "metrics", "utc"):
            assert entry[key] == result[key]
    assert len(ledger.read_text().splitlines()) == 2
