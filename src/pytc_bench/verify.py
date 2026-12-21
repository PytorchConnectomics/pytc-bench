"""Measure local fields against card pins and files against a local manifest."""

import json
from dataclasses import asdict
from pathlib import Path

import h5py

from .card import Card, RemoteField, validate_volume, validate_voxel_size
from .errors import IntegrityError
from .hashing import array_sha256, file_sha256, skeleton_sha256
from .layout import dataset_dir
from .skeleton import read_skeletons


def _measure_file(path: Path) -> dict:
    if path.name == "skeleton.h5":
        skeletons = read_skeletons(path)
        return {
            "count": len(skeletons),
            "nodes": sum(len(vertices) for vertices, _ in skeletons.values()),
            "skeleton_sha256": skeleton_sha256(skeletons),
        }
    with h5py.File(path, "r") as src:
        data = src["main"]
        if not isinstance(data, h5py.Dataset) or data.ndim != 3:
            raise IntegrityError(f"{path}: expected a ZYX array under main")
        return {
            "shape": list(data.shape),
            "dtype": str(data.dtype),
            "array_sha256": array_sha256(data),
        }


def _metadata(directory: Path) -> dict:
    path = directory / "meta.json"
    if not path.exists():
        return {}
    meta = json.loads(path.read_text())
    if not isinstance(meta, dict) or meta.keys() - {"offset_zyx", "ignore_value", "voxel_size_nm"}:
        raise IntegrityError(f"{path}: invalid volume metadata")
    if "voxel_size_nm" in meta:
        validate_voxel_size(meta["voxel_size_nm"], str(path) + ".voxel_size_nm", placeholders=False)
    ignores = meta.get("ignore_value", {})
    if not isinstance(ignores, dict) or any(
        key not in ("image", "label", "mask") or type(value) is not int
        for key, value in ignores.items()
    ):
        raise IntegrityError(f"{path}: expected ignore_value by array field")
    return meta


def measure_volumes(card: Card, directory: Path) -> dict:
    """Discover prepared fields and preserve declared resolutions and remote images."""
    volumes = {}
    names = {p.name for p in directory.iterdir() if p.is_dir()}
    names.update(
        name
        for name, volume in card.volumes.items()
        if any(isinstance(field, RemoteField) for field in volume.fields.values())
    )
    for name in sorted(names):
        folder = directory / name
        meta = _metadata(folder)
        ignores = meta.pop("ignore_value", {})
        fields = {}
        if name in card.volumes:
            volume = card.volumes[name]
            if volume.voxel_size_nm is not None:
                resolution = meta.setdefault("voxel_size_nm", volume.voxel_size_nm)
                for axis, value in volume.voxel_size_nm.items():
                    if value != "FILL:" and resolution[axis] != value:
                        raise IntegrityError(f"{folder}: voxel_size_nm mismatch")
            fields.update(
                (key, asdict(field))
                for key, field in volume.fields.items()
                if isinstance(field, RemoteField)
            )
        for path in sorted(folder.glob("*.h5")):
            if path.stem in fields:
                raise IntegrityError(f"{path}: expected a remote field")
            field = {"file": path.name, **_measure_file(path)}
            if path.stem in ignores:
                field["ignore_value"] = ignores.pop(path.stem)
            fields[path.stem] = field
        if ignores:
            raise IntegrityError(f"{folder}: ignore_value for missing array")
        if card.voxel_size_nm is None and "voxel_size_nm" not in meta:
            raise IntegrityError(f"{folder}: missing voxel_size_nm")
        if "voxel_size_nm" in meta:
            validate_voxel_size(
                meta["voxel_size_nm"], f"{folder}.voxel_size_nm", placeholders=False
            )
        volumes[name] = {"fields": fields, **meta}
        validate_volume(volumes[name], f"volumes.{name}")
    if not volumes:
        raise IntegrityError("No volumes prepared")
    return volumes


def _fields(card: Card, volumes):
    for name in card.volumes if volumes is None else volumes:
        volume = card.volumes[name]
        for key, field in volume.fields.items():
            if isinstance(field, RemoteField):
                yield f"{name}/{key}", {"remote": field.remote.url}
                continue
            expected = {k: v for k, v in asdict(field).items() if k != "file" and v is not None}
            expected["source_sha256"] = {src.name: src.sha256 for src in card.sources}
            if volume.offset_zyx is not None:
                expected["offset_zyx"] = volume.offset_zyx
            if volume.voxel_size_nm is not None:
                expected["voxel_size_nm"] = volume.voxel_size_nm
            yield f"{name}/{field.file}", expected


def _check_content(path, expected):
    measured = _measure_file(path)
    meta = _metadata(path.parent)
    for key in ("offset_zyx", "voxel_size_nm"):
        if key in meta:
            measured[key] = meta[key]
    if path.stem in meta.get("ignore_value", {}):
        measured["ignore_value"] = meta["ignore_value"][path.stem]
    for key, value in measured.items():
        if value != expected.get(key):
            raise IntegrityError(f"{path}: {key} mismatch")


def write_manifest(card: Card, directory: Path) -> None:
    files = {}
    for relative, expected in _fields(card, None):
        if "remote" in expected:
            files[relative] = expected
            continue
        path = directory / relative
        _check_content(path, expected)
        files[relative] = {**expected, "file_sha256": file_sha256(path)}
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
    for relative, expected in _fields(card, volumes):
        if "remote" in expected:
            results[relative] = expected
            continue
        path = directory / relative
        try:
            record = manifest["files"].get(relative)
            if not isinstance(record, dict):
                raise IntegrityError("missing manifest entry")
            if file_sha256(path) != record.get("file_sha256"):
                raise IntegrityError("file_sha256 mismatch")
            if deep:
                _check_content(path, expected)
            for key in expected.keys() | {"offset_zyx", "ignore_value", "voxel_size_nm"}:
                if record.get(key) != expected.get(key):
                    raise IntegrityError(f"manifest {key} mismatch")
            results[relative] = {**record, "ok": True}
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            results[relative] = {"ok": False, "error": str(exc)}
    return {"ok": all(r.get("ok", True) for r in results.values()), "files": results}


def require_verified(report: dict) -> None:
    if not report["ok"]:
        raise IntegrityError(
            ", ".join(
                f"{name}: {entry['error']}"
                for name, entry in report["files"].items()
                if not entry.get("ok", True)
            )
        )
