import json
from pathlib import Path

import h5py
import pytest
import yaml

from pytc_bench.card import get_card
from pytc_bench.fetch import fetch_dataset
from pytc_bench.hashing import file_sha256
from pytc_bench.layout import dataset_dir
from pytc_bench.verify import verify_dataset

CARD = Path(__file__).parent / "fixtures/cards/branches/card.yaml"


def test_measure_roundtrip(tiny, cli, local_source, tmp_path, monkeypatch, cache):
    card = tmp_path / "branches/card.yaml"
    card.parent.mkdir()
    raw = yaml.safe_load(CARD.read_text())
    volumes = raw["volumes"]
    volumes["local"]["fields"]["image"]["array_sha256"] = "FILL:"
    del volumes["outside"]["fields"]["skeleton"]
    raw["status"] = "draft"
    monkeypatch.setenv("PYTC_BENCH_CARDS", str(tmp_path))
    card.write_text(yaml.safe_dump(raw))
    sf = ["--source-file", f"labels.txt={local_source}"]
    measured = yaml.safe_load(cli("measure", "branches", *sf))
    assert measured == {"volumes": yaml.safe_load(CARD.read_text())["volumes"]}
    assert not (cache / "data").exists() and not list(cache.glob("measure-*"))
    raw.update(measured, status="ready")
    card.write_text(yaml.safe_dump(raw))
    assert json.loads(cli("measure", "branches", *sf, "--json")) == measured
    cli("fetch", "branches", *sf)
    result = json.loads(cli("verify", "branches", "--json"))
    assert result["ok"]
    assert result["files"]["public/image"] == {"remote": "precomputed://gs://example/image"}
    assert result["files"]["public/skeleton.h5"]["nodes"] == 4


@pytest.mark.parametrize("same_size", [True, False])
def test_measure_pins_before_prepare(
    tiny, cli, local_source, tmp_path, monkeypatch, cache, same_size
):
    raw = yaml.safe_load(CARD.read_text())
    card = tmp_path / "branches/card.yaml"
    card.parent.mkdir()
    card.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("PYTC_BENCH_CARDS", str(tmp_path))
    marker = tmp_path / "called"
    monkeypatch.setenv("BRANCHES_MARKER", str(marker))
    source = tmp_path / "labels.txt"
    source.write_bytes(local_source.read_bytes())
    args = ["measure", "branches", "--source-file", f"labels.txt={source}", "--json"]
    before = json.loads(cli(*args))
    marker.unlink()
    source.write_text(source.read_text().replace("0", "9" if same_size else "10", 1))
    error = json.loads(cli(*args, code=1))["error"]
    assert error["type"] == "IntegrityError"
    assert ("sha256" if same_size else "size") in error["message"]
    assert not marker.exists() and not list(cache.glob("measure-*"))
    raw["sources"][0].update(size=source.stat().st_size, sha256=file_sha256(source))
    card.write_text(yaml.safe_dump(raw))
    assert before != json.loads(cli(*args))
    assert marker.exists()


@pytest.mark.parametrize("key", ["offset_zyx", "ignore_value", "nodes", "count", "skeleton_sha256"])
def test_manifest_mismatch(tiny, local_source, key):
    card = get_card("branches")
    fetch_dataset(card, source_files={"labels.txt": local_source})
    folder = dataset_dir(card)
    manifest = folder / "MANIFEST.json"
    raw = json.loads(manifest.read_text())
    name = "local/label.h5" if key in ("offset_zyx", "ignore_value") else "local/skeleton.h5"
    record = raw["files"][name]
    assert key in record
    if key == "skeleton_sha256":
        with h5py.File(folder / name, "r+") as out:
            out["2/vertices"][0, 0] += 1
        record["file_sha256"] = file_sha256(folder / name)
    else:
        del record[key]
    manifest.write_text(json.dumps(raw))
    report = verify_dataset(card)
    assert not report["ok"] and key in report["files"][name]["error"]
