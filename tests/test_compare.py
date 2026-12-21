"""Fixed-file comparisons are separate from held-out dataset evaluation."""

import json

import h5py
import numpy as np
import pytest
import yaml

from pytc_bench.card import get_card
from pytc_bench.evaluate import compare
from pytc_bench.hashing import file_sha256
from pytc_bench.metrics.rand import adapted_rand
from pytc_bench.metrics.regions import gc_snemi_crop


@pytest.fixture
def files(tmp_path, monkeypatch):
    shape = (10, 16, 16)
    crop = gc_snemi_crop(shape)
    card = yaml.safe_load((get_card("snemi").card_dir / "card.yaml").read_text())
    card["heldout"]["submission"]["shape"] = list(shape)
    for volume in card["volumes"].values():
        for field in volume["fields"].values():
            field["shape"] = list(shape)
    card["eval"]["regions"]["gc"]["zyx_slice"] = [[s.start, s.stop] for s in crop]
    folder = tmp_path / "cards" / "snemi"
    folder.mkdir(parents=True)
    (folder / "card.yaml").write_text(yaml.safe_dump(card))
    monkeypatch.setenv("PYTC_BENCH_CARDS", str(folder.parent))

    ref = np.ones(shape, dtype=np.uint16)
    ref[:, :, 8:] = 2
    pred = np.zeros(shape, dtype=np.uint32)
    pred[crop] = ref[crop]
    pred[4, 5:10, 5:10] = 3
    paths = tmp_path / "pred.h5", tmp_path / "ref.h5"
    for path, data in zip(paths, (pred, ref)):
        with h5py.File(path, "w") as f:
            f["main"] = data
    return paths


def test_compare_explicit_files(cli, files, cache, tmp_path):
    pred, ref = files
    out = tmp_path / "report" / "metrics.json"
    args = ["compare", "snemi", "--pred", pred, "--reference", ref, "--out", out, "--json"]
    result = json.loads(cli(*args))
    assert result == json.loads(out.read_text())
    assert result["schema"] == "pytc-bench.comparison/1"
    assert result["scope"] == "retrospective" and "split" not in result
    assert result["region"] == "gc"
    assert result["zyx_slice"] == [[2, 7], [2, 14], [2, 14]]
    assert result["pred_file_sha256"] == file_sha256(pred)
    assert result["reference_file_sha256"] == file_sha256(ref)
    with h5py.File(pred) as p, h5py.File(ref) as r:
        crop = gc_snemi_crop(p["main"].shape)
        error, precision, recall = adapted_rand(p["main"][crop], r["main"][crop], all_stats=True)
    assert result["metrics"] == {
        "adapted_rand_error": error,
        "precision": precision,
        "recall": recall,
    }
    assert not cache.exists()
    cli(*args, code=1)
    assert result == json.loads(out.read_text())
    cli("eval", "snemi", "--split", "test", "--pred", pred, "--final", code=3)
    cli("compare", "snemi", "--pred", pred, code=2)
    cli(*args, "--split", "test", code=2)
    cli(*args, "--final", code=2)


def test_compare_requires_distinct_integer_volumes(files, cache):
    pred, ref = files
    card = get_card("snemi")
    with pytest.raises(ValueError, match="distinct"):
        compare(card, ref, ref)
    with h5py.File(ref, "a") as f:
        f["bad"] = np.zeros((10, 16, 16), dtype=np.float32)
        f["partial"] = np.ones((2, 4, 4), dtype=np.uint8)
        f["negative"] = np.full((10, 16, 16), -1, dtype=np.int16)
        f["labels"] = f["main"]
    with pytest.raises(ValueError, match="integer reference"):
        compare(card, pred, ref, reference_key="bad")
    with pytest.raises(ValueError, match="prediction shape"):
        compare(card, ref, pred, pred_key="partial")
    with pytest.raises(ValueError, match="nonnegative"):
        compare(card, pred, ref, reference_key="negative")
    with pytest.raises(ValueError, match="test ledger"):
        compare(card, pred, ref, out=cache / "receipts/test-ledger.jsonl")
    assert compare(card, pred, ref, reference_key="labels")["reference_key"] == "labels"
