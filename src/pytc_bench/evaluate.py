"""Verified local evaluation and portable JSON receipts."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

import h5py
import numpy as np

from . import __version__
from .card import Card
from .errors import PolicyError
from .hashing import array_sha256, file_sha256
from .layout import data_root, field_path
from .metrics.rand import adapted_rand
from .submission import read_prediction
from .verify import require_verified, verify_dataset


class Receipt(TypedDict):
    schema: str
    dataset: str
    split: str
    region: str
    zyx_slice: list[list[int]] | None
    gt_file_sha256: dict[str, str]
    gt_array_sha256: dict[str, str]
    pred_path: str
    pred_key: str
    pred_file_sha256: str
    pred_array_sha256: str
    metrics: dict[str, float]
    pytc_bench_version: str
    pytc_bench_git: dict | None
    utc: str


def _git_info() -> dict | None:
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return None


def evaluate(
    card: Card, split: str, pred_path: str | Path, region: str | None = None, pred_key: str = "main"
) -> Receipt:
    card.require_ready()
    selected = card.splits[split]
    if selected.role == "heldout":
        raise PolicyError(f"{card.id}/{split} is held out. Use pack-submission.")
    report = verify_dataset(card, volumes=selected.volumes)
    require_verified(report)
    if (
        len(selected.volumes) != 1
        or "arand" not in card.eval.metrics
        or card.eval.ignore_label != 0
    ):
        raise ValueError("Local eval requires one ARAND volume with ignore_label 0")
    volume = selected.volumes[0]
    field = card.volumes[volume].fields["label"]
    record = report["files"][f"{volume}/{field.file}"]
    region = region if region is not None else card.eval.default_region
    crop = card.eval.regions[region]
    with h5py.File(field_path(card, volume, "label"), "r") as gt_file:
        truth = gt_file["main"][()]
    pred = read_prediction(pred_path, pred_key, list(truth.shape))
    if any(s.stop is not None and s.stop > n for s, n in zip(crop.slices(), truth.shape)):
        raise ValueError(f"Region {region} exceeds volume bounds")
    if pred.min() < 0:
        raise ValueError("Predictions must use nonnegative instance IDs")
    with np.errstate(invalid="raise", divide="raise"):
        stats = adapted_rand(pred[crop.slices()], truth[crop.slices()], all_stats=True)
    if not np.isfinite(stats).all():
        raise ValueError("Undefined adapted Rand score")
    return Receipt(
        schema="pytc-bench.receipt/1",
        dataset=f"{card.id}@{card.version}",
        split=split,
        region=region,
        zyx_slice=crop.zyx_slice,
        gt_file_sha256={volume: record["file_sha256"]},
        gt_array_sha256={volume: record["array_sha256"]},
        pred_path=str(pred_path),
        pred_key=pred_key,
        pred_file_sha256=file_sha256(pred_path),
        pred_array_sha256=array_sha256(pred),
        metrics=dict(zip(("adapted_rand_error", "precision", "recall"), map(float, stats))),
        pytc_bench_version=__version__,
        pytc_bench_git=_git_info(),
        utc=datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
    )


def write_receipt(receipt: Receipt, out: str | Path | None = None) -> Path:
    if out is None:
        stamp = receipt["utc"].replace(":", "").replace("-", "")
        dataset = receipt["dataset"].replace("@", "-v")
        name = f"{dataset}-{receipt['split']}-{receipt['region']}-{stamp}.json"
        out = data_root() / "receipts" / name
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path
