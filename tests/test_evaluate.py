import hashlib
import json
from dataclasses import replace
from datetime import datetime

import h5py
import numpy as np
import pytest

from pytc_bench import __version__
from pytc_bench.card import get_card
from pytc_bench.errors import IntegrityError, PolicyError
from pytc_bench.evaluate import evaluate, write_receipt
from pytc_bench.hashing import array_sha256, file_sha256
from pytc_bench.layout import field_path
from pytc_bench.metrics.rand import adapted_rand


def test_receipt_and_metric(prepared, tmp_path):
    label = field_path(prepared, "train", "label")
    with h5py.File(label) as f:
        truth = f["main"][()]
    pred = np.random.default_rng(52).integers(0, 5, size=truth.shape, dtype=np.uint32)
    path = tmp_path / "pred.h5"
    with h5py.File(path, "w") as f:
        f["instances"] = pred
    receipt = evaluate(prepared, "train", path, pred_key="instances")
    bounds = np.s_[1:3, 0:3, 1:4]
    score = adapted_rand(pred[bounds], truth[bounds], all_stats=True)
    assert score != adapted_rand(pred, truth, all_stats=True)
    assert receipt["metrics"] == {
        "adapted_rand_error": score[0],
        "precision": score[1],
        "recall": score[2],
    }
    assert receipt["schema"] == "pytc-bench.receipt/2"
    assert receipt["split_role"] == "train" and receipt["pred_kind"] == "volume"
    assert receipt["dataset"] == "tiny@1" and receipt["split"] == "train"
    assert receipt["region"] == "center" and receipt["zyx_slice"] == [[1, 3], [0, 3], [1, 4]]
    assert receipt["gt_file_sha256"] == {"train": file_sha256(label)}
    assert receipt["gt_array_sha256"] == {"train": array_sha256(truth)}
    assert receipt["pred_file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt["pred_array_sha256"] == array_sha256(pred)
    assert receipt["pred_path"] == str(path) and receipt["pred_key"] == "instances"
    assert receipt["pytc_bench_version"] == __version__
    git = receipt["pytc_bench_git"]
    assert git is None or (len(git["commit"]) == 40 and type(git["dirty"]) is bool)
    assert (
        datetime.fromisoformat(receipt["utc"].replace("Z", "+00:00")).utcoffset().total_seconds()
        == 0
    )


def test_heldout_refused_before_io(tmp_path):
    with pytest.raises(PolicyError):
        evaluate(get_card("snemi"), "test", tmp_path / "missing")


def test_public_arand_python_api(prepared, tmp_path, cache):
    public = replace(prepared.splits["train"], role="test")
    card = replace(prepared, splits={"public": public})
    label = field_path(card, "train", "label")
    with pytest.raises(PolicyError, match="--final"):
        evaluate(card, "public", label)
    assert not (cache / "receipts").exists()
    receipt = evaluate(card, "public", label, final=True)
    assert receipt["test_ledger_index"] == 1
    assert receipt["metrics"]["adapted_rand_error"] == 0.0
    # Saving another copy of the same result is not a second evaluation.
    write_receipt(receipt, tmp_path / "copy.json")
    ledger = cache / "receipts/test-ledger.jsonl"
    assert json.loads(ledger.read_text())["metrics"] == receipt["metrics"]


def test_corrupt_gt_refused(prepared, tmp_path):
    field_path(prepared, "train", "label").write_bytes(b"corrupt")
    with pytest.raises(IntegrityError, match="file_sha256"):
        evaluate(prepared, "train", tmp_path / "missing")


def test_shape_mismatch(prepared, tmp_path):
    pred = tmp_path / "wrong.h5"
    with h5py.File(pred, "w") as f:
        f["main"] = np.ones((2, 3, 4), dtype=np.uint32)
    with pytest.raises(ValueError, match="shape"):
        evaluate(prepared, "train", pred)
