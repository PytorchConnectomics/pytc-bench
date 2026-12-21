"""Integrity-checked source caching and transactional dataset preparation."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen as _open_url

from .card import Card, Source
from .errors import IntegrityError
from .hashing import file_sha256
from .layout import data_root, dataset_dir, source_path
from .objects import ObjectStore, load_manifest
from .verify import measure_volumes, verify_dataset, write_manifest


def _copy_verified(src, output, name, expected_size, expected_hash):
    digest = sha256()
    size = 0
    for block in iter(lambda: src.read(1024 * 1024), b""):
        output.write(block)
        size += len(block)
        digest.update(block)
    if size != expected_size:
        raise IntegrityError(f"{name}: expected size {expected_size}, got {size}")
    if digest.hexdigest() != expected_hash:
        raise IntegrityError(f"{name}: sha256 mismatch")


def _fetch_objects(card, source, local):
    entries = load_manifest(card, source)
    base = source_path(source)
    root, tmp = base / "objects", base / "tmp"
    if root.is_symlink() or tmp.is_symlink():
        raise IntegrityError(f"{source.name}: unexpected link in object cache")
    tmp.mkdir(parents=True, exist_ok=True)
    canonical = root.resolve()

    def fetch(item):
        key = item["key"]
        dest = root / key
        if dest.resolve() != canonical / key:
            raise IntegrityError(f"{key}: unexpected link in object cache")
        if (
            dest.is_file()
            and dest.stat().st_size == item["size"]
            and file_sha256(dest) == item["sha256"]
        ):
            if local is not None:
                original = Path(local) / key
                if not original.is_file() or original.stat().st_size != item["size"]:
                    raise IntegrityError(f"{key}: missing or size mismatch")
                if file_sha256(original) != item["sha256"]:
                    raise IntegrityError(f"{key}: sha256 mismatch")
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = None
        try:
            with NamedTemporaryFile(dir=tmp, delete=False) as output:
                part = Path(output.name)
                src = (
                    (Path(local) / key).open("rb")
                    if local is not None
                    else _open_url(source.url + quote(key))
                )
                with src:
                    _copy_verified(src, output, key, item["size"], item["sha256"])
            part.replace(dest)
        except OSError as exc:
            raise IntegrityError(f"{key}: {exc}") from exc
        finally:
            if part is not None:
                part.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, entries))
    return ObjectStore(root, frozenset(item["key"] for item in entries))


def fetch_source(
    source: Source, local: str | Path | None = None, *, card: Card | None = None
) -> Path | ObjectStore:
    if source.sha256 == "FILL:" or source.size == "FILL:":
        raise IntegrityError(f"{source.name}: measure requires pinned size and sha256")
    if source.objects is not None:
        if card is None:
            raise IntegrityError(f"{source.name}: object sources require a card")
        return _fetch_objects(card, source, local)
    dest = source_path(source)
    if dest.exists():
        if dest.stat().st_size == source.size and file_sha256(dest) == source.sha256:
            # A warm cache must not conceal a change to an explicit measurement input.
            if local is not None:
                if Path(local).stat().st_size != source.size:
                    raise IntegrityError(f"{source.name}: size mismatch")
                if file_sha256(Path(local)) != source.sha256:
                    raise IntegrityError(f"{source.name}: sha256 mismatch")
            return dest
        if local is None:
            raise IntegrityError(
                f"Corrupt cached source {dest}, supply --source-file to replace it"
            )

    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    output = part.open("wb")  # a stale .part from a killed run is overwritten
    try:
        with output, open(local, "rb") if local is not None else _open_url(source.url) as src:
            _copy_verified(src, output, source.name, source.size, source.sha256)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
        with suppress(OSError):  # Remove an empty directory after a failed download.
            dest.parent.rmdir()
    return dest


def _promote(tmp: Path, final: Path) -> None:
    backup = final.with_name(f"{final.name}.old-{os.getpid()}")
    replacing = final.exists()
    if replacing:
        final.rename(backup)
    try:
        tmp.rename(final)
    except BaseException:
        if replacing:
            backup.rename(final)
        raise
    if replacing:
        shutil.rmtree(backup)


def _preparation_inputs(card, source_files):
    if not card.prepare:
        raise ValueError(f"{card.id} has no preparation function")
    overrides = source_files or {}
    sources = {s.name: fetch_source(s, overrides.get(s.name), card=card) for s in card.sources}
    module, name = card.prepare.rsplit(".", 1)
    return getattr(import_module(module), name), sources


def measure_dataset(card: Card, *, source_files: dict[str, str | Path] | None = None) -> dict:
    prepare, sources = _preparation_inputs(card, source_files)
    root = data_root()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=f"measure-{card.id}-") as tmp:
        prepare(sources, Path(tmp))
        return {"volumes": measure_volumes(card, Path(tmp))}


def fetch_dataset(
    card: Card, force: bool = False, *, source_files: dict[str, str | Path] | None = None
) -> dict:
    card.require_ready()
    final = dataset_dir(card)
    if final.exists() and not force:
        cached = False
        with suppress(IntegrityError):
            cached = verify_dataset(card, deep=True)["ok"]
        if cached:
            # Never let a prepared cache mask bad pins or an explicit mirror.
            for source in card.sources:
                if source_files and source.name in source_files:
                    fetch_source(source, source_files[source.name], card=card)
                elif source.objects is not None:
                    load_manifest(card, source)
            return {"status": "cached"}

    prepare, sources = _preparation_inputs(card, source_files)
    tmp = final.with_name(f"{final.name}.tmp-{os.getpid()}")
    tmp.mkdir(parents=True)
    try:
        prepare(sources, tmp)
        write_manifest(card, tmp)
        _promote(tmp, final)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return {"status": "prepared"}
