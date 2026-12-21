"""Pinned, prefix-relative object manifests and anonymous S3 inventory tools."""

import gzip
import json
import re
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from hashlib import md5, sha256
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import urlopen as _open_url

from .card import Card, Source, validate_prefix
from .errors import IntegrityError
from .hashing import file_sha256

_SCHEMA = "pytc-bench.objects/1"
_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*|\.z(?:array|group|attrs)")
_MIB = 1024**2


@dataclass(frozen=True)
class ObjectStore:
    """The authenticated inventory is the only authority on chunk presence."""

    _root: Path
    _keys: frozenset[str]

    def keys(self):
        return self._keys

    def __contains__(self, key):
        return key in self._keys

    def path(self, key: str) -> Path:
        if key not in self:
            raise KeyError(key)
        return self._root / key


def _validate(entries, *, pinned):
    if not isinstance(entries, list) or not entries:
        raise IntegrityError("Expected a nonempty object list")
    seen = set()
    for item in entries:
        required = {"key", "size", "etag"}
        if pinned:
            required.add("sha256")
        if not isinstance(item, dict) or item.keys() != required:
            raise IntegrityError("Invalid object fields")
        key = item["key"]
        if (
            not isinstance(key, str)
            or key.endswith(".part")
            or not all(_SEGMENT.fullmatch(s) for s in key.split("/"))
        ):
            raise IntegrityError(f"Invalid object key {key!r}")
        if key in seen:
            raise IntegrityError(f"Duplicate object key {key!r}")
        seen.add(key)
        if type(item["size"]) is not int or item["size"] < 0:
            raise IntegrityError(f"{key}: invalid size")
        if not isinstance(item["etag"], str) or not item["etag"]:
            raise IntegrityError(f"{key}: invalid ETag")
        if pinned and (
            not isinstance(item["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", item["sha256"])
        ):
            raise IntegrityError(f"{key}: invalid sha256")
    for key in seen:
        segments = key.split("/")
        if any("/".join(segments[:i]) in seen for i in range(1, len(segments))):
            raise IntegrityError(f"File/directory collision at {key!r}")


def load_manifest(card: Card, source: Source) -> list[dict]:
    if card.card_dir is None or source.objects in (None, "FILL:"):
        raise IntegrityError(f"{source.name}: missing object manifest")
    path = (card.card_dir / source.objects).resolve()
    if not path.is_relative_to(card.card_dir):
        raise IntegrityError(f"{source.name}: manifest outside card directory")
    data = path.read_bytes()
    if not data or sha256(data).hexdigest() != source.sha256:
        raise IntegrityError(f"{source.name}: manifest sha256 mismatch")
    try:
        doc = json.loads(gzip.decompress(data))
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        raise IntegrityError(f"{source.name}: invalid compressed manifest") from exc
    if not isinstance(doc, dict) or doc.get("schema") != _SCHEMA or doc.get("url") != source.url:
        raise IntegrityError(f"{source.name}: manifest schema or url mismatch")
    entries = doc.get("objects")
    _validate(entries, pinned=True)
    if sum(item["size"] for item in entries) != source.size:
        raise IntegrityError(f"{source.name}: manifest total size mismatch")
    if entries != sorted(entries, key=lambda obj: obj["key"]):
        raise IntegrityError(f"{source.name}: manifest keys must be sorted")
    return entries


def list_s3(prefix_url: str) -> list[dict]:
    """Read all pages of a path-style ListObjectsV2 response."""
    validate_prefix(prefix_url)
    parts = urlsplit(prefix_url)
    bucket, _, prefix = parts.path.lstrip("/").partition("/")
    if not bucket:
        raise ValueError("Expected an S3 bucket")
    endpoint = f"https://{parts.netloc}/{bucket}"
    query = {"list-type": "2", "prefix": prefix}
    result = []
    tokens = set()
    while True:
        with _open_url(f"{endpoint}?{urlencode(query)}") as response:
            root = ET.parse(response).getroot()
        for obj in root.findall("{*}Contents"):
            key = obj.findtext("{*}Key", "")
            if not key.startswith(prefix):
                raise IntegrityError(f"Unexpected S3 key {key!r}")
            result.append(
                {
                    "key": key[len(prefix) :],
                    "size": int(obj.findtext("{*}Size", "")),
                    "etag": obj.findtext("{*}ETag", "").strip('"'),
                }
            )
        truncated = root.findtext("{*}IsTruncated")
        if truncated == "false":
            return result
        token = root.findtext("{*}NextContinuationToken")
        if truncated != "true" or not token or token in tokens:
            raise IntegrityError("Invalid S3 pagination")
        tokens.add(token)
        query["continuation-token"] = token


def etag_matches(path: Path, etag: str) -> bool:
    """Check plain and multipart S3 ETags when pinning an existing mirror."""
    tag, _, count = etag.strip('"').lower().partition("-")
    if not count:
        digest = md5(usedforsecurity=False)
        with path.open("rb") as src:
            for block in iter(lambda: src.read(_MIB), b""):
                digest.update(block)
        return digest.hexdigest() == tag
    if not count.isdecimal() or not (n := int(count)):
        return False
    size = path.stat().st_size
    rounded = (size + n * _MIB - 1) // (n * _MIB)
    for mib in dict.fromkeys((8, 15, 16, rounded)):
        part = mib * _MIB
        if not part or (size + part - 1) // part != n:
            continue
        digest = md5(usedforsecurity=False)
        with path.open("rb") as src:
            while block := src.read(part):
                digest.update(md5(block, usedforsecurity=False).digest())
        if digest.hexdigest() == tag:
            return True
    return False


def pin_objects(
    prefix_url: str, out: Path, local: Path | None = None, *, name: str | None = None
) -> dict:
    validate_prefix(prefix_url)
    entries = list_s3(prefix_url)
    _validate(entries, pinned=False)
    entries.sort(key=lambda obj: obj["key"])
    stale = []
    for obj in entries:
        key = obj["key"]
        if local is not None:
            path = local / key
            if (
                not path.is_file()
                or path.stat().st_size != obj["size"]
                or not etag_matches(path, obj["etag"])
            ):
                stale.append(key)
                continue
            obj["sha256"] = file_sha256(path)
        else:
            digest = sha256()
            size = 0
            with _open_url(prefix_url + quote(key)) as src:
                for block in iter(lambda: src.read(_MIB), b""):
                    digest.update(block)
                    size += len(block)
            if size != obj["size"]:
                raise IntegrityError(f"{key}: size mismatch")
            obj["sha256"] = digest.hexdigest()
    if stale:
        raise IntegrityError("Missing or stale mirror objects: " + ", ".join(stale))
    doc = {"schema": _SCHEMA, "url": prefix_url, "objects": entries}
    data = gzip.compress(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return {
        "name": name or out.name.removesuffix(".json.gz"),
        "url": prefix_url,
        "sha256": sha256(data).hexdigest(),
        "size": sum(obj["size"] for obj in entries),
        "objects": f"objects/{out.name}" if out.parent.name == "objects" else out.name,
    }
