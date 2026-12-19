"""Measure prepared arrays against the card and files against a local manifest."""

import json
from pathlib import Path

import h5py
import numpy as np

from .card import Card, Field
from .errors import IntegrityError
from .hashing import array_sha256, file_sha256
from .layout import dataset_dir


def _fields(card, volumes):
    for name in card.volumes if volumes is None else volumes:
        for field in card.volumes[name].fields.values():
            yield f"{name}/{field.file}", field


def _check_array(path: Path, field: Field) -> None:
    with h5py.File(path, "r") as src:
        data = src["main"]
        if not isinstance(data, h5py.Dataset) or list(data.shape) != field.shape:
            raise IntegrityError(f"{path}: shape mismatch")
        if data.dtype != np.dtype(field.dtype):
            raise IntegrityError(f"{path}: dtype mismatch")
        if array_sha256(data[()]) != field.array_sha256:
            raise IntegrityError(f"{path}: array_sha256 mismatch")


def _metadata(card: Card, field: Field) -> dict:
    return {
        "source_sha256": {src.name: src.sha256 for src in card.sources},
        "shape": field.shape,
        "dtype": field.dtype,
        "array_sha256": field.array_sha256,
    }


def write_manifest(card: Card, directory: Path) -> None:
    files = {}
    for relative, field in _fields(card, None):
        path = directory / relative
        _check_array(path, field)
        files[relative] = {**_metadata(card, field), "file_sha256": file_sha256(path)}
    manifest = {"dataset": f"{card.id}@{card.version}", "files": files}
    (directory / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify_dataset(card: Card, deep: bool = True, *, volumes: list[str] | None = None) -> dict:
    """Return a result for each expected field, including missing or corrupt files."""
    card.require_ready()
    directory = dataset_dir(card)
    try:
        manifest = json.loads((directory / "MANIFEST.json").read_text())
    except (OSError, ValueError) as exc:
        raise IntegrityError(f"Cannot read MANIFEST.json: {exc}") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("dataset") != f"{card.id}@{card.version}"
        or not isinstance(manifest.get("files"), dict)
    ):
        raise IntegrityError("Invalid MANIFEST.json")
    results = {}
    for relative, field in _fields(card, volumes):
        path = directory / relative
        try:
            record = manifest["files"].get(relative)
            if not isinstance(record, dict):
                raise IntegrityError("missing manifest entry")
            if file_sha256(path) != record.get("file_sha256"):
                raise IntegrityError("file_sha256 mismatch")
            if deep:
                _check_array(path, field)
            for key, expected in _metadata(card, field).items():
                if record.get(key) != expected:
                    raise IntegrityError(f"manifest {key} mismatch")
            results[relative] = {"ok": True, **record}
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            results[relative] = {"ok": False, "error": str(exc)}
    return {"ok": all(r["ok"] for r in results.values()), "files": results}


def require_verified(report: dict) -> None:
    if not report["ok"]:
        raise IntegrityError(
            ", ".join(
                f"{name}: {entry['error']}"
                for name, entry in report["files"].items()
                if not entry["ok"]
            )
        )
