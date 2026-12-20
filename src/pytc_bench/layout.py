"""Paths shared by preparation, verification and scoring."""

import os
from dataclasses import asdict
from pathlib import Path

from .card import Card, Field, RemoteField, Source


def data_root() -> Path:
    return Path(os.environ.get("PYTC_BENCH_DATA", "~/.cache/pytc-bench")).expanduser()


def source_path(source: Source) -> Path:
    return data_root() / "sources" / source.sha256 / source.name


def dataset_dir(card: Card) -> Path:
    return data_root() / "data" / card.id / f"v{card.version}"


def field_path(card: Card, volume: str, field: str = "image") -> Path:
    card.require_ready()
    spec = card.volumes[volume].fields[field]
    if isinstance(spec, RemoteField):
        raise TypeError(f"{volume}/{field} is remote")
    return dataset_dir(card) / volume / spec.file


def field_location(card: Card, volume: str, field: str) -> dict:
    card.require_ready()
    spec = card.volumes[volume].fields[field]
    if isinstance(spec, RemoteField):
        return asdict(spec)
    return {"path": str(field_path(card, volume, field))}


def dataset_paths(card: Card, split: str | None = None) -> list[dict]:
    card.require_ready()
    entries = []
    for name in card.splits if split is None else [split]:
        selected = card.splits[name]
        for key in selected.volumes:
            volume = card.volumes[key]
            fields = {}
            for field, spec in volume.fields.items():
                if isinstance(spec, RemoteField):
                    fields[field] = {"kind": "remote", **asdict(spec)}
                    continue
                path = field_path(card, key, field).absolute()
                info = {
                    "kind": "array" if isinstance(spec, Field) else "skeleton",
                    "path": str(path),
                    "exists": path.is_file(),
                }
                if isinstance(spec, Field) and spec.ignore_value is not None:
                    info["ignore_value"] = spec.ignore_value
                fields[field] = info
            entries.append(
                {
                    "volume": key,
                    "split": name,
                    "role": selected.role,
                    "offset_zyx": volume.offset_zyx or [0, 0, 0],
                    "voxel_size_nm": volume.voxel_size_nm or card.voxel_size_nm,
                    "fields": fields,
                }
            )
    return entries
