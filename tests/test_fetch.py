import json
from dataclasses import replace

import pytest

from pytc_bench.errors import IntegrityError
from pytc_bench.fetch import fetch_source
from pytc_bench.layout import source_path


@pytest.mark.parametrize("bad", ["size", "sha256"])
@pytest.mark.parametrize("local", [True, False])
def test_bad_source(tiny, local_source, cache, tmp_path, bad, local):
    wrong = tmp_path / "wrong"
    wrong.write_bytes(b"x" * (tiny.sources[0].size + (bad == "size")))
    source = replace(tiny.sources[0], url=wrong.as_uri())
    with pytest.raises(IntegrityError, match=bad):
        fetch_source(source, wrong if local else None)
    assert not list(cache.rglob("*.part"))
    assert not source_path(source).parent.exists()


@pytest.mark.parametrize("bad", ["size", "sha256"])
def test_bad_source_cli(tiny, tmp_path, cli, cache, bad):
    wrong = tmp_path / "wrong"
    source = tiny.sources[0]
    wrong.write_bytes(b"x" * (source.size + (bad == "size")))
    error = json.loads(
        cli("fetch", tiny.id, "--source-file", f"{source.name}={wrong}", "--json", code=1)
    )["error"]
    assert error["type"] == "IntegrityError" and bad in error["message"]
    assert not list(cache.rglob("*.part"))
    assert not (cache / "sources" / source.sha256).exists()
    assert not (cache / "data" / tiny.id).exists()


def test_file_url_and_corrupt_cached_source(tiny, local_source, tmp_path, cache):
    src = tmp_path / "source"
    src.write_bytes(local_source.read_bytes())
    source = replace(tiny.sources[0], url=src.as_uri())
    cached = fetch_source(source)
    assert cached == cache / "sources" / source.sha256 / source.name
    assert cached.read_bytes() == local_source.read_bytes()
    src.unlink()
    assert fetch_source(source) == cached
    cached.write_bytes(b"x" * source.size)
    with pytest.raises(IntegrityError, match="Corrupt"):
        fetch_source(source)
    assert fetch_source(source, local_source).read_bytes() == local_source.read_bytes()


def test_stale_part_is_overwritten(tiny, local_source):
    source = tiny.sources[0]
    part = source_path(source).with_name(source.name + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(b"left over by a killed fetch")
    assert fetch_source(source, local_source).read_bytes() == local_source.read_bytes()
    assert not part.exists()
