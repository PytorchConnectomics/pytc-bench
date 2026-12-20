"""Integrity-checked source caching and transactional dataset preparation."""

import os
import shutil
from contextlib import suppress
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .card import Card, Source
from .errors import IntegrityError
from .hashing import file_sha256
from .layout import data_root, dataset_dir, source_path
from .verify import measure_volumes, verify_dataset, write_manifest


def fetch_source(source: Source, local: str | Path | None = None) -> Path:
    if source.sha256 == "FILL:" or source.size == "FILL:":
        raise IntegrityError(f"{source.name}: measure requires pinned size and sha256")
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


def _preparation_inputs(card, source_files):
    if not card.prepare:
        raise ValueError(f"{card.id} has no preparation function")
    overrides = source_files or {}
    sources = {s.name: fetch_source(s, overrides.get(s.name)) for s in card.sources}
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
        with suppress(IntegrityError):
            if verify_dataset(card, deep=True)["ok"]:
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
