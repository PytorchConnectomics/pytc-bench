import json
from pathlib import Path

from pytc_bench.card import get_card
from pytc_bench.fetch import fetch_dataset
from pytc_bench.layout import field_path


def test_paths_before_and_after_fetch(tiny, cli, cache, local_source):
    card = get_card("branches")
    args = ["paths", card.id, "--split", "tune"]
    (row,) = json.loads(cli(*args, "--json"))
    assert (row["volume"], row["split"], row["role"]) == ("local", "tune", "tune")
    assert row["voxel_size_nm"] == {"z": 20, "y": 9, "x": 9}
    assert row["offset_zyx"] == [10, 20, 30]
    assert row["fields"]["label"]["ignore_value"] == -1
    assert cli(*args).splitlines() == [f["path"] for f in row["fields"].values()]
    for name, field in row["fields"].items():
        path = Path(field["path"])
        assert path.is_absolute() and path.is_relative_to(cache)
        assert path == field_path(card, "local", name)
        assert field["exists"] is False
        assert field["kind"] == ("skeleton" if name == "skeleton" else "array")
    fetch_dataset(card, source_files={local_source.name: local_source})
    (fetched,) = json.loads(cli(*args, "--json"))
    assert all(f["exists"] for f in fetched["fields"].values())


def test_remote_on_empty_cache(tiny, cli, cache):
    remote = {
        "format": "precomputed",
        "mip": 0,
        "url": "precomputed://gs://example/image",
        "voxel_size_nm": {"z": 20, "y": 9, "x": 9},
    }
    rows = json.loads(cli("paths", "branches", "--json"))
    assert {row["split"] for row in rows} == {"test", "tune", "outside"}
    public = next(row for row in rows if row["split"] == "test")
    assert public["role"] == "test" and public["offset_zyx"] == [0, 0, 0]
    assert public["fields"]["image"] == {"kind": "remote", "remote": remote}
    assert remote["url"] in cli("paths", "branches", "--split", "test").splitlines()
    args = ["path", "branches", "public", "--field", "image"]
    assert json.loads(cli(*args, "--json")) == {"remote": remote}
    assert cli(*args) == remote["url"]
    assert not cache.exists()
