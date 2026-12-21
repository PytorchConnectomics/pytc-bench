import json
from dataclasses import replace
from hashlib import sha256

import h5py
import numpy as np
import pytest
import yaml

from pytc_bench.card import Split, get_card
from pytc_bench.evaluate import evaluate
from pytc_bench.fetch import fetch_dataset
from pytc_bench.hashing import array_sha256, file_sha256, skeleton_sha256
from pytc_bench.layout import dataset_dir, dataset_paths
from pytc_bench.skeleton import read_skeletons, write_skeletons
from pytc_bench.verify import measure_volumes, verify_dataset, write_manifest

GT = {
    "A": np.array([[[0, 0, 1, 1, 2, 2]]], np.int32),
    "B": np.array([[[1, 1, 1, 1, 2, 2, 2, 2]]], np.int32),
}
PRED = {"A": GT["A"], "B": np.ones_like(GT["B"])}


@pytest.fixture
def multi(tmp_path, tiny, monkeypatch):
    folder = tmp_path / "cards/pair"
    folder.mkdir(parents=True)
    pred = tmp_path / "pred"
    pred.mkdir()
    raw = tiny.to_dict()
    raw.update(
        id="pair", voxel_size_nm=None, splits={"valid": {"role": "test", "volumes": ["B", "A"]}}
    )
    raw["eval"]["metrics"] = ["are_vi"]
    raw["eval"]["default_region"] = "full"
    raw["eval"]["regions"]["center"]["zyx_slice"] = [[0, 1], [0, 1], [1, 3]]
    directory = dataset_dir(replace(tiny, id="pair"))
    for i, (name, truth) in enumerate(GT.items()):
        d = directory / name
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"voxel_size_nm": {"z": 2 + i, "y": 3, "x": 3}}))
        with h5py.File(d / "label.h5", "w") as f:
            f["main"] = truth
        with h5py.File(pred / f"{name}.h5", "w") as f:
            f["instances"] = PRED[name]
    raw["volumes"] = measure_volumes(tiny, directory)
    (folder / "card.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("PYTC_BENCH_CARDS", str(folder.parent))
    card = get_card("pair")
    write_manifest(card, directory)
    return card, pred


def test_final(multi, cache, cli):
    card, pred = multi
    args = ["eval", "pair", "--split", "valid", "--pred", pred, "--pred-key", "instances", "--json"]
    assert "--final" in json.loads(cli(*args, code=3))["error"]["message"]
    result = json.loads(cli(*args, "--final"))
    assert result["schema"] == "pytc-bench.receipt/2"
    assert result["pred_path"] == str(pred)
    assert result["test_ledger_index"] == 1
    # B merges two equally large objects. Of 28 predicted pairs, 12 are correct.
    expected = {
        "are": (0, 0.4),
        "are_precision": (1, 1),
        "are_recall": (1, 3 / 7),
        "vi": (0, 1),
        "vi_split": (0, 0),
        "vi_merge": (0, 1),
        "vi_old": (0, 1),
        "gt_fg_frac": (2 / 3, 1),
    }
    metrics = result["metrics"]
    assert len(metrics) == 3 * len(expected)
    for metric, (a, b) in expected.items():
        assert metrics[f"A/{metric}"] == pytest.approx(a)
        assert metrics[f"B/{metric}"] == pytest.approx(b)
        assert metrics[f"mean/{metric}"] == pytest.approx((a + b) / 2)
    entries = {}
    for name, arr in PRED.items():
        path = pred / f"{name}.h5"
        entries[name] = {
            "path": str(path),
            "file_sha256": file_sha256(path),
            "array_sha256": array_sha256(arr),
        }
    assert result["pred_volumes"] == entries
    assert result["gt_array_sha256"] == {n: array_sha256(gt) for n, gt in GT.items()}
    assert result["gt_file_sha256"] == {
        n: file_sha256(dataset_dir(card) / n / "label.h5") for n in GT
    }
    for key in ("file_sha256", "array_sha256"):
        data = json.dumps(
            {k: v[key] for k, v in entries.items()}, sort_keys=True, separators=(",", ":")
        )
        assert result["pred_" + key] == sha256(data.encode()).hexdigest()
    ledger = cache / "receipts/test-ledger.jsonl"
    assert len(ledger.read_text().splitlines()) == 1
    assert json.loads(ledger.read_text())["metrics"] == metrics
    assert len(list(ledger.parent.glob("*.json"))) == 1


@pytest.mark.parametrize("failure", ["missing", "extra", "lut", "region", "file", "negative"])
def test_refusal(multi, cache, failure):
    card, pred = multi
    kwargs = {"pred_path": pred}
    match = failure
    if failure == "missing":
        (pred / "B.h5").unlink()
    elif failure == "extra":
        (pred / "C.h5").touch()
    elif failure == "lut":
        kwargs = {"pred_lut": pred}
        match = "--pred DIR"
    elif failure == "region":
        kwargs.update(region="center")
    elif failure == "file":
        kwargs.update(pred_path=pred / "A.h5")
        match = "--pred DIR"
    else:
        with h5py.File(pred / "A.h5", "r+") as f:
            f["instances"][0, 0, 0] = -1
    with pytest.raises(ValueError, match=match):
        evaluate(card, "valid", pred_key="instances", final=True, **kwargs)
    assert not (cache / "receipts").exists()


def test_verify_per_volume_metadata(multi):
    card, _ = multi
    assert [r["voxel_size_nm"]["z"] for r in dataset_paths(card)] == [3, 2]
    path = dataset_dir(card) / "A/meta.json"
    path.write_text(json.dumps({"voxel_size_nm": {"z": 10, "y": 3, "x": 3}}))
    report = verify_dataset(card)
    assert not report["ok"] and "voxel_size_nm" in report["files"]["A/label.h5"]["error"]


def test_multi_nerl(tiny, local_source, tmp_path):
    pytest.importorskip("em_erl")
    card = get_card("branches")
    fetch_dataset(card, source_files={local_source.name: local_source})
    root = dataset_dir(card)
    # Shift the second skeleton to match its volume offset.

    skeletons = read_skeletons(root / "local/skeleton.h5")
    shifted = {k: (v + [1, 0, 0], e) for k, (v, e) in skeletons.items()}
    write_skeletons(root / "outside/skeleton.h5", shifted)

    second = card.volumes["outside"]
    second = replace(
        second,
        fields={
            **second.fields,
            "skeleton": replace(
                second.fields["skeleton"], skeleton_sha256=skeleton_sha256(shifted)
            ),
        },
    )
    card = replace(
        card,
        volumes={**card.volumes, "outside": second},
        splits={"both": Split("tune", ["local", "outside"])},
    )
    write_manifest(card, root)
    pred = tmp_path / "pred"
    pred.mkdir()
    for name in ("local", "outside"):
        seg = np.ones((3, 4, 5), dtype=np.uint16)
        if name == "local":
            seg[1, 2:4, 3] = 2
        with h5py.File(pred / f"{name}.h5", "w") as f:
            f["main"] = seg
    result = evaluate(card, "both", pred)
    metrics = result["metrics"]
    assert set(result["gt_skeleton_sha256"]) == {"local", "outside"}
    assert metrics["mean/nerl_t0"] == 0.5
    for key in [k.split("/")[1] for k in metrics if k.startswith("local/")]:
        assert metrics["mean/" + key] == pytest.approx(
            (metrics["local/" + key] + metrics["outside/" + key]) / 2
        )
