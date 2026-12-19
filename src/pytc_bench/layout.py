"""Paths shared by preparation, verification and scoring."""

import os
from pathlib import Path

from .card import Card, Source


def data_root() -> Path:
    return Path(os.environ.get("PYTC_BENCH_DATA", "~/.cache/pytc-bench")).expanduser()


def source_path(source: Source) -> Path:
    return data_root() / "sources" / source.sha256 / source.name


def dataset_dir(card: Card) -> Path:
    return data_root() / "data" / card.id / f"v{card.version}"


def field_path(card: Card, volume: str, field: str = "image") -> Path:
    card.require_ready()
    spec = card.volumes[volume].fields[field]
    return dataset_dir(card) / volume / spec.file
