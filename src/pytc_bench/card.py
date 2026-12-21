"""Typed card schema and discovery. All dimensions and bounds are in ZYX order."""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import yaml

from .errors import CardError, PolicyError


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    sha256: str
    size: int | str
    hf: dict[str, str] | None = None
    objects: str | None = None


@dataclass(frozen=True)
class Field:
    file: str
    shape: list[int] | str
    dtype: str
    array_sha256: str
    ignore_value: int | None = None


@dataclass(frozen=True)
class SkeletonField:
    file: str
    count: int | str
    nodes: int | str
    skeleton_sha256: str


@dataclass(frozen=True)
class Remote:
    format: str
    url: str
    mip: int
    voxel_size_nm: dict[str, float | str]


@dataclass(frozen=True)
class RemoteField:
    remote: Remote


@dataclass(frozen=True)
class Volume:
    fields: dict[str, Field | SkeletonField | RemoteField]
    voxel_size_nm: dict[str, float | str] | None = None
    offset_zyx: list[int] | None = None


@dataclass(frozen=True)
class Split:
    role: str
    volumes: list[str]


@dataclass(frozen=True)
class Region:
    zyx_slice: list[list[int]] | None
    source: str

    def slices(self) -> tuple[slice, ...]:
        if self.zyx_slice is None:
            return (slice(None),) * 3
        return tuple(slice(start, stop) for start, stop in self.zyx_slice)


@dataclass(frozen=True)
class Nerl:
    merge_thresholds: list[int | str]
    length_unit: str


@dataclass(frozen=True)
class Evaluation:
    metrics: list[str]
    regions: dict[str, Region]
    default_region: str
    ignore_label: int | str
    nerl: Nerl | None = None


@dataclass(frozen=True)
class Submission:
    file: str
    key: str
    shape: list[int]
    dtype_kind: str


@dataclass(frozen=True)
class Heldout:
    evaluator: str
    submission: Submission


@dataclass(frozen=True)
class Card:
    id: str
    version: int
    status: str
    title: str
    license: str
    citation: str
    voxel_size_nm: dict[str, float | str] | None
    sources: list[Source]
    prepare: str | None
    volumes: dict[str, Volume]
    splits: dict[str, Split]
    eval: Evaluation
    heldout: Heldout | None
    card_dir: Path | None = dataclass_field(default=None, compare=False, repr=False)

    def to_dict(self) -> dict:
        raw = asdict(self)
        del raw["card_dir"]
        return raw

    def resolution(self, volume: str) -> dict:
        return self.volumes[volume].voxel_size_nm or self.voxel_size_nm

    def require_ready(self) -> None:
        if self.status != "ready":
            raise PolicyError(f"{self.id} is a draft")


def _check(condition, path, message):
    if not condition:
        raise CardError(path, message)


def _keys(obj, path, required, optional=()):
    _check(isinstance(obj, dict), path, "expected a mapping")
    for key in required:
        _check(key in obj, f"{path}.{key}", "missing key")
    for key in obj:
        _check(key in required or key in optional, f"{path}.{key}", "unknown key")


def _text(value, path):
    _check(isinstance(value, str) and value.strip(), path, "expected a nonempty string")


def _name(value, path):
    _text(value, path)
    _check(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", value), path, "invalid name")


def _named_items(obj, path):
    _check(isinstance(obj, dict) and obj, path, "expected a nonempty mapping")
    for name, item in obj.items():
        _name(name, f"{path}.{name}")
        yield name, item


def _no_placeholders(obj, path):
    if isinstance(obj, dict):
        for key, value in obj.items():
            _no_placeholders(key, f"{path}.{key}")
            _no_placeholders(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            _no_placeholders(value, f"{path}.{i}")
    elif isinstance(obj, str):
        _check("FILL:" not in obj, path, "FILL: is only valid on draft cards")


def validate_voxel_size(obj, path, *, placeholders=True):
    _keys(obj, path, ("z", "y", "x"))
    for axis, value in obj.items():
        _check(
            (placeholders and value == "FILL:")
            or (type(value) in (float, int) and 0 < value < math.inf),
            f"{path}.{axis}",
            "expected a positive size in nm",
        )


def _shape(value, path):
    _check(
        isinstance(value, list)
        and len(value) == 3
        and all(type(n) is int and n > 0 for n in value),
        path,
        "expected positive ZYX shape",
    )


def _digest(value, path):
    _check(
        value == "FILL:" or (isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)),
        path,
        "expected SHA-256",
    )


def _source(obj, path):
    _keys(obj, path, ("name", "url", "sha256", "size"), ("hf", "objects"))
    if obj["name"] != "FILL:":
        _name(obj["name"], f"{path}.name")
    _digest(obj["sha256"], f"{path}.sha256")
    size = obj["size"]
    _check(size == "FILL:" or (type(size) is int and size >= 0), f"{path}.size", "invalid size")
    url = obj["url"]
    _text(url, f"{path}.url")
    try:
        parts = urlsplit(url)
    except ValueError as exc:
        raise CardError(f"{path}.url", str(exc)) from exc
    if url != "FILL:":
        _check(
            parts.scheme == "file" or (parts.scheme in ("https", "http") and parts.hostname),
            f"{path}.url",
            "expected HTTP(S) or file URL",
        )
        _check(
            not re.search(r"/resolve/(?![0-9a-f]{40}/)", url),
            f"{path}.url",
            "resolve URLs must have a pinned revision",
        )
    objects = obj.get("objects")
    if objects is not None:
        _check(obj.get("hf") is None, f"{path}.objects", "cannot combine objects and hf")
        validate_prefix(url, f"{path}.url")
        _text(objects, f"{path}.objects")
        if objects != "FILL:":
            for segment in objects.split("/"):
                _name(segment, f"{path}.objects")
    if (parts.hostname or "").rstrip(".") == "huggingface.co":
        _check(obj.get("hf") is not None, f"{path}.hf", "required for Hugging Face")
    if obj.get("hf") is not None:
        hf = obj["hf"]
        _keys(hf, f"{path}.hf", ("repo", "repo_type", "revision", "path"))
        for key in hf:
            _text(hf[key], f"{path}.hf.{key}")
        _check(hf["repo_type"] in ("model", "dataset"), f"{path}.hf.repo_type", "invalid type")
        revision = hf["revision"]
        if url != "FILL:" or revision != "FILL:":
            _check(re.fullmatch("[0-9a-f]{40}", revision), f"{path}.hf.revision", "invalid commit")
            _check(f"/resolve/{revision}/" in parts.path, f"{path}.url", "revision mismatch")
    return Source(**obj)


def validate_prefix(url, path="url"):
    parts = urlsplit(url)
    _check(
        parts.scheme == "https"
        and parts.hostname
        and url.endswith("/")
        and "?" not in url
        and "#" not in url,
        path,
        "expected an HTTPS prefix ending in /",
    )


def _remote(obj, path):
    _keys(obj, path, ("format", "url", "mip", "voxel_size_nm"))
    _check(obj["format"] == "precomputed", f"{path}.format", "expected precomputed")
    url = obj["url"]
    _text(url, f"{path}.url")
    _check(re.fullmatch(r"precomputed://\S+", url), f"{path}.url", "expected precomputed:// URL")
    mip = obj["mip"]
    _check(type(mip) is int and mip >= 0, f"{path}.mip", "expected nonnegative integer")
    validate_voxel_size(obj["voxel_size_nm"], f"{path}.voxel_size_nm")
    return RemoteField(Remote(**obj))


def validate_volume(obj, path):
    _keys(obj, path, ("fields",), ("voxel_size_nm", "offset_zyx"))
    if obj.get("voxel_size_nm") is not None:
        validate_voxel_size(obj["voxel_size_nm"], f"{path}.voxel_size_nm")
    offset = obj.get("offset_zyx")
    if offset is not None:
        _check(
            isinstance(offset, list) and len(offset) == 3 and all(type(n) is int for n in offset),
            f"{path}.offset_zyx",
            "expected three integer ZYX offsets",
        )
    fields = {}
    for name, field in _named_items(obj["fields"], f"{path}.fields"):
        p = f"{path}.fields.{name}"
        _check(name in ("image", "label", "mask", "skeleton"), p, "unknown field")
        if isinstance(field, dict) and "remote" in field:
            _check(name == "image", p, "only images can be remote")
            _keys(field, p, ("remote",))
            fields[name] = _remote(field["remote"], f"{p}.remote")
            continue
        if name == "skeleton":
            _keys(field, p, ("file", "count", "nodes", "skeleton_sha256"))
            _check(field["file"] == "skeleton.h5", f"{p}.file", "expected skeleton.h5")
            for key in ("count", "nodes"):
                n = field[key]
                _check(
                    n == "FILL:" or (type(n) is int and n > 0),
                    f"{p}.{key}",
                    "expected positive integer",
                )
            _digest(field["skeleton_sha256"], f"{p}.skeleton_sha256")
            fields[name] = SkeletonField(**field)
            continue
        _keys(field, p, ("file", "shape", "dtype", "array_sha256"), ("ignore_value",))
        _check(field["file"] == f"{name}.h5", f"{p}.file", f"expected {name}.h5")
        ignore = field.get("ignore_value")
        _check(ignore is None or type(ignore) is int, f"{p}.ignore_value", "expected integer")
        if field["shape"] != "FILL:":
            _shape(field["shape"], f"{p}.shape")
        dtype = field["dtype"]
        _text(dtype, f"{p}.dtype")
        if dtype != "FILL:":
            try:
                _check(np.dtype(dtype).kind in "biuf", f"{p}.dtype", "expected numeric dtype")
            except (TypeError, ValueError) as exc:
                raise CardError(f"{p}.dtype", "invalid dtype") from exc
        _digest(field["array_sha256"], f"{p}.array_sha256")
        fields[name] = Field(**field)
    return Volume(fields, obj.get("voxel_size_nm"), offset)


def _nerl(obj):
    _keys(obj, "eval.nerl", ("merge_thresholds", "length_unit"))
    path = "eval.nerl.merge_thresholds"
    thresholds = obj["merge_thresholds"]
    _check(isinstance(thresholds, list) and thresholds, path, "expected nonempty list")
    for i, t in enumerate(thresholds):
        _check(
            t == "FILL:" or (type(t) is int and t >= 0),
            f"{path}.{i}",
            "expected nonnegative integer",
        )
    _check(len(set(thresholds)) == len(thresholds), path, "duplicate threshold")
    _check(obj["length_unit"] in ("voxel", "nm"), "eval.nerl.length_unit", "expected voxel or nm")
    return Nerl(**obj)


def _evaluation(obj):
    _keys(obj, "eval", ("metrics", "regions", "default_region", "ignore_label"), ("nerl",))
    metrics = obj["metrics"]
    _check(
        isinstance(metrics, list)
        and metrics
        and all(m in ("arand", "nerl", "are_vi") for m in metrics),
        "eval.metrics",
        "expected arand, are_vi or nerl",
    )
    nerl = _nerl(obj.get("nerl")) if "nerl" in metrics or obj.get("nerl") is not None else None
    regions = {}
    for name, region in _named_items(obj["regions"], "eval.regions"):
        path = f"eval.regions.{name}"
        _keys(region, path, ("zyx_slice", "source"))
        _text(region["source"], f"{path}.source")
        bounds = region["zyx_slice"]
        if bounds is not None:
            _check(
                isinstance(bounds, list) and len(bounds) == 3, f"{path}.zyx_slice", "expected ZYX"
            )
            for i, pair in enumerate(bounds):
                _check(
                    isinstance(pair, list)
                    and len(pair) == 2
                    and all(type(v) is int for v in pair)
                    and 0 <= pair[0] < pair[1],
                    f"{path}.zyx_slice.{i}",
                    "invalid bounds",
                )
        regions[name] = Region(**region)
    default = obj["default_region"]
    _check(isinstance(default, str) and default in regions, "eval.default_region", "unknown region")
    ignore = obj["ignore_label"]
    _check(type(ignore) is int or ignore == "FILL:", "eval.ignore_label", "expected an integer")
    if "are_vi" in metrics:
        _check(ignore == 0, "eval.ignore_label", "are_vi requires ignore_label 0")
    return Evaluation(metrics, regions, default, ignore, nerl)


def _heldout(obj):
    if obj is None:
        return None
    _keys(obj, "heldout", ("evaluator", "submission"))
    _text(obj["evaluator"], "heldout.evaluator")
    sub = obj["submission"]
    _keys(sub, "heldout.submission", ("file", "key", "shape", "dtype_kind"))
    _name(sub["file"], "heldout.submission.file")
    _text(sub["key"], "heldout.submission.key")
    _shape(sub["shape"], "heldout.submission.shape")
    _check(sub["dtype_kind"] == "integer", "heldout.submission.dtype_kind", "expected integer")
    return Heldout(obj["evaluator"], Submission(**sub))


def validate_card(raw: dict, *, card_dir: Path | None = None) -> Card:
    _keys(
        raw,
        "card",
        (
            "id",
            "version",
            "status",
            "title",
            "license",
            "citation",
            "voxel_size_nm",
            "sources",
            "prepare",
            "volumes",
            "splits",
            "eval",
        ),
        ("heldout",),
    )
    _check(raw["status"] in ("ready", "draft"), "status", "expected ready or draft")
    if raw["status"] == "ready":
        _no_placeholders(raw, "card")
    _name(raw["id"], "id")
    _check(type(raw["version"]) is int and raw["version"] >= 1, "version", "expected integer >= 1")
    for key in ("title", "license", "citation"):
        _text(raw[key], key)
    if raw["voxel_size_nm"] is not None:
        validate_voxel_size(raw["voxel_size_nm"], "voxel_size_nm")
    _check(isinstance(raw["sources"], list) and raw["sources"], "sources", "expected sources")
    sources = [_source(obj, f"sources.{i}") for i, obj in enumerate(raw["sources"])]
    _check(len({s.name for s in sources}) == len(sources), "sources", "duplicate name")
    prepare = raw["prepare"]
    if prepare is not None:
        _text(prepare, "prepare")
        _check(
            "." in prepare and all(s.isidentifier() for s in prepare.split(".")),
            "prepare",
            "expected a dotted callable",
        )

    volumes = {
        name: validate_volume(obj, f"volumes.{name}")
        for name, obj in _named_items(raw["volumes"], "volumes")
    }
    if raw["voxel_size_nm"] is None:
        for name, volume in volumes.items():
            _check(
                volume.voxel_size_nm is not None,
                f"volumes.{name}.voxel_size_nm",
                "required without a card resolution",
            )
    splits = {}
    for name, obj in _named_items(raw["splits"], "splits"):
        path = f"splits.{name}"
        _keys(obj, path, ("role", "volumes"))
        _check(obj["role"] in ("train", "tune", "test", "heldout"), f"{path}.role", "invalid role")
        refs = obj["volumes"]
        _check(isinstance(refs, list) and refs, f"{path}.volumes", "expected volume names")
        for i, ref in enumerate(refs):
            _check(isinstance(ref, str) and ref in volumes, f"{path}.volumes.{i}", "unknown volume")
            annotated = bool({"label", "skeleton"}.intersection(volumes[ref].fields))
            if obj["role"] == "heldout":
                _check(
                    not annotated,
                    f"volumes.{ref}.fields",
                    "heldout volumes cannot contain labels or skeletons",
                )
            if obj["role"] == "test":
                _check(annotated, f"volumes.{ref}.fields", "test requires a label or skeleton")
        _check(len(set(refs)) == len(refs), f"{path}.volumes", "duplicate volume")
        splits[name] = Split(**obj)
    evaluation = _evaluation(raw["eval"])
    heldout = _heldout(raw.get("heldout"))
    _check(
        (heldout is not None) == any(split.role == "heldout" for split in splits.values()),
        "heldout",
        "provide a heldout block exactly when a split is heldout",
    )
    _check_region_bounds(evaluation, volumes, heldout)
    return Card(
        **{
            **raw,
            "sources": sources,
            "volumes": volumes,
            "splits": splits,
            "eval": evaluation,
            "heldout": heldout,
            "card_dir": card_dir,
        }
    )


def _check_region_bounds(evaluation, volumes, heldout):
    """Every fixed region must fit inside every known volume and submission shape."""
    shapes = [
        (f"volumes.{v}.fields.{f}.shape", spec.shape)
        for v, vol in volumes.items()
        for f, spec in vol.fields.items()
        if isinstance(spec, Field) and isinstance(spec.shape, list)
    ]
    if heldout is not None:
        shapes.append(("heldout.submission.shape", heldout.submission.shape))
    for name, region in evaluation.regions.items():
        if region.zyx_slice is None:
            continue
        for where, shape in shapes:
            _check(
                all(stop <= n for (_, stop), n in zip(region.zyx_slice, shape)),
                f"eval.regions.{name}.zyx_slice",
                f"exceeds {where} {shape}",
            )


def discover_cards() -> dict[str, Card]:
    packaged = Path(__file__).parent / "datasets"
    paths = {p.parent.name: p for p in sorted(packaged.glob("*/card.yaml"))}
    overrides = {}
    for root in os.getenv("PYTC_BENCH_CARDS", "").split(os.pathsep):
        if not root:
            continue
        for path in sorted(Path(root).glob("*/card.yaml")):
            name = path.parent.name
            _check(name not in overrides, str(path), f"duplicate id {name}")
            overrides[name] = path
    paths.update(overrides)
    cards = {}
    for name, path in paths.items():
        try:
            raw = yaml.load(
                path.read_text(encoding="utf-8"),
                Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
            )
            card = validate_card(raw, card_dir=path.parent.resolve())
        except yaml.YAMLError as exc:
            raise CardError(str(path), str(exc)) from exc
        _check(card.id == name, str(path), "id must match directory")
        cards[card.id] = card
    return cards


def get_card(dataset: str) -> Card:
    cards = discover_cards()
    if dataset not in cards:
        raise CardError("id", f"unknown dataset {dataset!r}")
    return cards[dataset]
