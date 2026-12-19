"""Integrity-checked source caching and transactional dataset preparation."""

import os
import shutil
from contextlib import suppress
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from urllib.request import urlopen

from .card import Card, Source
from .errors import IntegrityError
from .hashing import file_sha256
from .layout import dataset_dir, source_path
from .verify import verify_dataset, write_manifest


def fetch_source(source: Source, local: str | Path | None = None) -> Path:
    dest = source_path(source)
    if dest.exists():
        if dest.stat().st_size == source.size and file_sha256(dest) == source.sha256:
            return dest
        if local is None:
            raise IntegrityError(
                f"Corrupt cached source {dest}, supply --source-file to replace it"
            )

    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    output = part.open("wb")  # a stale .part from a killed run is overwritten
    try:
        digest = sha256()
        size = 0
        with output, open(local, "rb") if local is not None else urlopen(source.url) as src:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                output.write(block)
                size += len(block)
                digest.update(block)
        if size != source.size:
            raise IntegrityError(f"{source.name}: expected size {source.size}, got {size}")
        if digest.hexdigest() != source.sha256:
            raise IntegrityError(f"{source.name}: sha256 mismatch")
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


def fetch_dataset(
    card: Card, force: bool = False, *, source_files: dict[str, str | Path] | None = None
) -> dict:
    card.require_ready()
    final = dataset_dir(card)
    if final.exists() and not force:
        with suppress(IntegrityError):
            if verify_dataset(card, deep=True)["ok"]:
                return {"status": "cached"}

    if not card.prepare:
        raise ValueError(f"{card.id} has no preparation function")
    module, name = card.prepare.rsplit(".", 1)
    prepare = getattr(import_module(module), name)
    overrides = source_files or {}
    sources = {s.name: fetch_source(s, overrides.get(s.name)) for s in card.sources}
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
