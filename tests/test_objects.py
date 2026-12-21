import gzip
import io
import json
from dataclasses import replace
from hashlib import md5, sha256
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

from pytc_bench import fetch, objects
from pytc_bench.card import Source, get_card
from pytc_bench.cli import main
from pytc_bench.errors import IntegrityError
from pytc_bench.layout import source_path

URL = "https://example.invalid/bucket/prefix/"
DATA = {"data.zarr/.zgroup": b"{}", "img/0.1.0": b"abcd"}


def inventory():
    return [
        {"key": key, "size": len(data), "etag": md5(data).hexdigest()}
        for key, data in reversed(DATA.items())
    ]


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    root = tmp_path / "mirror"
    for key, data in DATA.items():
        (root / key).parent.mkdir(parents=True)
        (root / key).write_bytes(data)
    monkeypatch.setattr(objects, "list_s3", lambda url: inventory())
    return root


@pytest.fixture
def pinned(mirror, tmp_path, tiny):
    out = tmp_path / "objects/seed.json.gz"
    source = Source(**objects.pin_objects(URL, out, mirror))
    return replace(tiny, card_dir=tmp_path, sources=[source]), source


def test_resume_and_integrity(pinned, monkeypatch):
    card, src = pinned
    calls = []
    root = source_path(src)

    def download(url):
        assert url.startswith(URL)
        assert list((root / "tmp").iterdir())
        assert all(
            p.relative_to(root / "objects").as_posix() in DATA
            for p in (root / "objects").rglob("*")
            if p.is_file()
        )
        key = url.removeprefix(URL)
        calls.append(key)
        return io.BytesIO(DATA[key])

    monkeypatch.setattr(fetch, "_open_url", download)
    store = fetch.fetch_source(src, card=card)
    assert sorted(calls) == sorted(DATA)
    calls.clear()
    assert store.keys() == DATA.keys()
    assert not list((root / "tmp").iterdir())
    key = "img/0.1.0"
    assert store.path(key) == root / "objects" / key
    extra = "img/0.1.1"
    (root / "objects" / extra).write_bytes(b"extra")
    assert extra not in store
    with pytest.raises(KeyError):
        store.path(extra)
    (root / "objects" / extra).unlink()
    fetch.fetch_source(src, card=card)
    assert calls == []
    store.path(key).unlink()
    fetch.fetch_source(src, card=card)
    store.path(key).write_bytes(b"xxxx")
    fetch.fetch_source(src, card=card)
    assert calls == [key, key] and store.path(key).read_bytes() == DATA[key]


@pytest.mark.parametrize("value,match", [(b"short", "size"), (b"xxxx", "sha256")])
def test_corrupt_download(pinned, monkeypatch, value, match):
    card, src = pinned
    monkeypatch.setattr(
        fetch,
        "_open_url",
        lambda url: io.BytesIO(value if url.endswith("0.1.0") else DATA[url.removeprefix(URL)]),
    )
    with pytest.raises(IntegrityError, match=f"img/0.1.0: .*{match}"):
        fetch.fetch_source(src, card=card)
    assert not (source_path(src) / "objects/img/0.1.0").exists()
    assert not list((source_path(src) / "tmp").iterdir())


@pytest.mark.parametrize("warm", [True, False])
@pytest.mark.parametrize("damage", [None, b"xxxx", b"x"])
def test_directory_override(pinned, monkeypatch, mirror, damage, warm):
    monkeypatch.setattr(fetch, "_open_url", lambda url: pytest.fail(url))
    card, src = pinned
    key = "img/0.1.0"
    if warm:
        store = fetch.fetch_source(src, mirror, card=card)
        assert store.path(key).read_bytes() == DATA[key]
    if damage is None:
        (mirror / key).unlink()
    else:
        (mirror / key).write_bytes(damage)
    with pytest.raises(IntegrityError, match=key):
        fetch.fetch_source(src, mirror, card=card)


@pytest.mark.parametrize("garbage", [True, False])
def test_authenticate_before_parse(pinned, monkeypatch, garbage):
    card, src = pinned
    path = card.card_dir / src.objects
    if garbage:
        path.write_bytes(b"tampered")
    else:
        src = replace(src, sha256="f" * 64)
    monkeypatch.setattr(
        gzip, "decompress", lambda data: pytest.fail("parsed before authentication")
    )
    with pytest.raises(IntegrityError, match="manifest sha256"):
        fetch.fetch_source(src, card=card)


@pytest.mark.parametrize(
    "keys",
    [
        ["a/./b"],
        ["a/../b"],
        ["/a"],
        ["a//b"],
        ["a\\b"],
        ["a\x00b"],
        ["x.part"],
        [".hidden"],
        ["a", "a/b"],
        ["a", "a-b", "a/b"],
        ["a", "a"],
        ["b", "a"],
    ],
)
def test_invalid_inventory(pinned, keys):
    card, src = pinned
    path = card.card_dir / src.objects
    doc = json.loads(gzip.decompress(path.read_bytes()))
    doc["objects"] = [dict(doc["objects"][0], key=key, size=0) for key in keys]
    data = gzip.compress(json.dumps(doc).encode())
    path.write_bytes(data)
    with pytest.raises(IntegrityError, match="key|collision"):
        objects.load_manifest(card, replace(src, sha256=sha256(data).hexdigest(), size=0))


def test_manifest_card_binding(pinned):
    card, src = pinned
    for change in ({"url": URL + "other/"}, {"size": 0}):
        with pytest.raises(IntegrityError, match="mismatch"):
            objects.load_manifest(card, replace(src, **change))


def test_deterministic_cli_and_override(pinned, mirror, monkeypatch, tmp_path, capsys):
    card, src = pinned
    dest = tmp_path / "emneuron/objects/seed.json.gz"
    args = ["pin-objects", "--name", "seed", "--url", URL, "--out", str(dest)]
    assert main([*args, "--local", str(mirror)]) == 0
    block = yaml.safe_load(capsys.readouterr().out)
    monkeypatch.setattr(objects, "_open_url", lambda url: io.BytesIO(DATA[url.removeprefix(URL)]))
    assert main([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == block
    assert dest.read_bytes() == (card.card_dir / src.objects).read_bytes()
    raw = dict(card.to_dict(), id="emneuron", sources=[block])
    (dest.parent.parent / "card.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("PYTC_BENCH_CARDS", str(tmp_path))
    override = get_card("emneuron")
    assert override.card_dir == dest.parent.parent
    assert objects.load_manifest(override, override.sources[0])[0]["key"] == min(DATA)
    assert main(["check"]) == 0
    dest.write_bytes(b"changed")
    assert main(["check"]) == 1


def test_stale_mirror(mirror, monkeypatch, tmp_path):
    monkeypatch.setattr(objects, "_open_url", lambda url: pytest.fail(url))
    (mirror / "img/0.1.0").write_bytes(b"xxxx")
    (mirror / "data.zarr/.zgroup").unlink()
    out = tmp_path / "stale.json.gz"
    with pytest.raises(IntegrityError, match="data.zarr/.zgroup, img/0.1.0"):
        objects.pin_objects(URL, out, mirror)
    assert not out.exists()


@pytest.mark.parametrize("mib", [8, 15])
def test_multipart(tmp_path, mib):
    first, last = b"x" * (mib * 2**20), b"tail"
    etag = md5(md5(first).digest() + md5(last).digest()).hexdigest() + "-2"
    path = tmp_path / "parts"
    path.write_bytes(first + last)
    assert objects.etag_matches(path, etag)
    assert not objects.etag_matches(path, "0" * 32 + "-2")


def test_list_pages(monkeypatch):
    calls = []

    def page(url):
        parts = urlsplit(url)
        assert parts.path == "/bucket"
        calls.append(parse_qs(parts.query))
        n = len(calls)
        return io.BytesIO(
            f"""<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
        <IsTruncated>{"true" if n == 1 else "false"}</IsTruncated>
        <Contents><Key>prefix/{n}</Key><ETag>"abc"</ETag><Size>42</Size></Contents>
        <NextContinuationToken>n+/=</NextContinuationToken></ListBucketResult>""".encode()
        )

    monkeypatch.setattr(objects, "_open_url", page)
    assert objects.list_s3(URL) == [{"key": k, "etag": "abc", "size": 42} for k in ("1", "2")]
    query = {"list-type": ["2"], "prefix": ["prefix/"]}
    assert calls == [query, {**query, "continuation-token": ["n+/="]}]


def test_prepared_cache_checks_mirror_and_pin(pinned, prepared, mirror, monkeypatch):
    from pytc_bench.layout import dataset_dir
    from pytc_bench.verify import write_manifest

    monkeypatch.setattr(fetch, "_open_url", lambda url: pytest.fail(url))
    card, source = pinned
    write_manifest(card, dataset_dir(prepared))
    assert fetch.fetch_dataset(card, source_files={source.name: mirror}) == {"status": "cached"}
    (mirror / "img/0.1.0").write_bytes(b"xxxx")
    with pytest.raises(IntegrityError, match="img/0.1.0"):
        fetch.fetch_dataset(card, source_files={source.name: mirror})
    (card.card_dir / source.objects).write_bytes(b"changed")
    with pytest.raises(IntegrityError, match="manifest sha256"):
        fetch.fetch_dataset(card)


def test_cache_link_cannot_alias_another_key(pinned, mirror):
    card, source = pinned
    store = fetch.fetch_source(source, mirror, card=card)
    path = store.path("img/0.1.0")
    other = store.path("data.zarr/.zgroup")
    path.unlink()
    path.symlink_to(other)
    with pytest.raises(IntegrityError, match="link"):
        fetch.fetch_source(source, mirror, card=card)
    assert other.read_bytes() == DATA["data.zarr/.zgroup"]
