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
from .card import Card, Field
from .errors import PolicyError
from .hashing import array_sha256, file_sha256
from .layout import data_root, field_path
from .metrics.nerl import extract_nerl_score_outputs, import_em_erl, skeleton_voi
from .metrics.rand import adapted_rand
from .skeleton import read_skeletons, skeleton_graph
from .submission import read_prediction
from .verify import require_verified, verify_dataset


class _ExtraFields(TypedDict, total=False):
    gt_skeleton_sha256: dict[str, str]
    merge_thresholds: list[int]
    length_unit: str
    test_ledger_index: int


class Receipt(_ExtraFields):
    schema: str
    dataset: str
    split: str
    split_role: str
    region: str
    zyx_slice: list[list[int]] | None
    gt_file_sha256: dict[str, str]
    gt_array_sha256: dict[str, str]
    pred_path: str
    pred_kind: str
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


def _local_volume(card, split, *, allow_test):
    card.require_ready()
    selected = card.splits[split]
    if selected.role == "heldout":
        raise PolicyError(f"{card.id}/{split} is held out. Use pack-submission.")
    if selected.role == "test" and not allow_test:
        raise PolicyError(f"{card.id}/{split} is a public test split. Pass --final to log a score.")
    if len(selected.volumes) != 1:
        raise ValueError(f"{card.id}/{split}: expected a single evaluation volume")
    return selected.volumes[0]


def _graph(card, volume):
    spec = card.volumes[volume]
    skeletons = read_skeletons(field_path(card, volume, "skeleton"))
    unit = card.eval.nerl.length_unit if card.eval.nerl else "voxel"
    return skeleton_graph(skeletons, unit, spec.voxel_size_nm or card.voxel_size_nm)


def export_nodes(card: Card, split: str, out: str | Path) -> dict:
    # Public coordinates and skeleton membership may be exported before scoring.
    volume = _local_volume(card, split, allow_test=True)
    spec = card.volumes[volume]
    if "skeleton" not in spec.fields:
        raise ValueError(f"{volume} has no skeleton")
    require_verified(verify_dataset(card, volumes=[volume]))
    _, nodes, ids = _graph(card, volume)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as dest:
        dest.create_dataset("nodes_zyx", data=nodes, track_times=False)
        dest.create_dataset("node_skeleton_id", data=ids, track_times=False)
        dest.attrs["dataset"] = card.id
        dest.attrs["split"] = split
        dest.attrs["order"] = "pytc-bench.skeleton_graph/1"
        dest.attrs["voxel_size_nm"] = json.dumps(spec.voxel_size_nm or card.voxel_size_nm)
    return {"path": str(path), "num_nodes": len(nodes)}


def _arand(card, volume, pred_path, pred_key, crop):
    with h5py.File(field_path(card, volume, "label"), "r") as gt_file:
        truth = gt_file["main"][()]
    pred = read_prediction(pred_path, pred_key, list(truth.shape))
    if pred.min() < 0:
        raise ValueError("Predictions must use nonnegative instance IDs")
    with np.errstate(invalid="raise", divide="raise"):
        stats = adapted_rand(pred[crop.slices()], truth[crop.slices()], all_stats=True)
    if not np.isfinite(stats).all():
        raise ValueError("Undefined adapted Rand score")
    return pred, dict(zip(("adapted_rand_error", "precision", "recall"), map(float, stats)))


def _read_lut(path, key, size):
    # em_erl's loader casts to uint64 and dispatches on suffix. Check the on-disk
    # type first and only send its native single-dataset HDF5 format through it.
    with h5py.File(path, "r") as src:
        data = src[key]
        if not isinstance(data, h5py.Dataset) or data.shape != (size,):
            raise ValueError(f"Expected LUT of length {size} under key {key!r}")
        if data.dtype.kind not in "iu":
            raise ValueError("Expected integer LUT")
        if (
            key != "main"
            or len(src) != 1
            or data.dtype != np.uint64
            or Path(path).suffix.lower() not in (".h5", ".hdf5")
        ):
            return data[()]
    from em_erl import load_node_segment_lut

    return load_node_segment_lut(path)


def _nerl(card, volume, path, key, is_lut):
    spec = card.volumes[volume]
    image = spec.fields.get("image")
    if not is_lut and not isinstance(image, Field):
        raise ValueError("remote image: use pytc-bench nodes + --pred-lut")
    graph, nodes, _ = _graph(card, volume)
    if is_lut:
        pred = lut = _read_lut(path, key, len(nodes))
    else:
        pred = read_prediction(path, key, image.shape)
        local = nodes - np.asarray(spec.offset_zyx or [0, 0, 0])
        if np.any(local < 0) or np.any(local >= pred.shape):
            raise ValueError("Skeleton node outside prediction bounds after subtracting offset_zyx")
        lut = pred[tuple(local.T)]
    if pred.min() < 0:
        raise ValueError("Predictions must use nonnegative instance IDs")
    lut = lut.astype(np.uint64, copy=False)
    gt = np.asarray(graph.node_skeleton_index, dtype=np.uint64) + 1
    split, merge, total = skeleton_voi(lut, gt)
    metrics = {
        "num_nodes": len(lut),
        "node_coverage": float(np.mean(lut != 0)),
        "voi_split": split,
        "voi_merge": merge,
        "voi_sum": total,
    }
    _, compute_erl_score, _ = import_em_erl()
    for threshold in card.eval.nerl.merge_thresholds:
        score = compute_erl_score(graph, lut, None, merge_threshold=threshold)
        score.compute_erl()
        pred_erl, gt_erl, count, _ = extract_nerl_score_outputs(score)
        if not np.isfinite([gt_erl, pred_erl]).all() or gt_erl <= 0:
            raise ValueError("Undefined ERL score")
        metrics[f"nerl_t{threshold}"] = pred_erl / gt_erl
        metrics[f"pred_erl_t{threshold}"] = pred_erl
        metrics[f"gt_erl_t{threshold}"] = gt_erl
        metrics["num_skeletons"] = count
    return pred, metrics


def evaluate(
    card: Card,
    split: str,
    pred_path: str | Path | None = None,
    region: str | None = None,
    pred_key: str = "main",
    *,
    pred_lut: str | Path | None = None,
    final: bool = False,
    save: bool = False,
    out: str | Path | None = None,
) -> Receipt:
    """Score a verified volume. Public test scores always persist a receipt and ledger entry."""
    volume = _local_volume(card, split, allow_test=final)
    role = card.splits[split].role
    if (pred_path is None) == (pred_lut is None):
        raise ValueError("Supply exactly one of --pred or --pred-lut")
    is_lut = pred_lut is not None
    path = pred_lut if is_lut else pred_path
    fields = card.volumes[volume].fields
    region = region if region is not None else card.eval.default_region
    crop = card.eval.regions[region]
    report = verify_dataset(card, volumes=[volume])
    require_verified(report)

    use_nerl = "nerl" in card.eval.metrics and "skeleton" in fields
    if use_nerl:
        if crop.zyx_slice is not None:
            raise ValueError("NERL requires the full skeleton region")
        pred, metrics = _nerl(card, volume, path, pred_key, is_lut)
        record = report["files"][f"{volume}/skeleton.h5"]
    elif "arand" in card.eval.metrics and "label" in fields and card.eval.ignore_label == 0:
        if is_lut:
            raise ValueError("ARAND requires --pred")
        pred, metrics = _arand(card, volume, path, pred_key, crop)
        record = report["files"][f"{volume}/label.h5"]
    else:
        raise ValueError(f"No applicable metric for {card.id}/{split}")

    receipt = Receipt(
        schema="pytc-bench.receipt/2",
        dataset=f"{card.id}@{card.version}",
        split=split,
        split_role=role,
        region=region,
        zyx_slice=crop.zyx_slice,
        gt_file_sha256={volume: record["file_sha256"]},
        gt_array_sha256={} if use_nerl else {volume: record["array_sha256"]},
        pred_path=str(path),
        pred_kind="lut" if is_lut else "volume",
        pred_key=pred_key,
        pred_file_sha256=file_sha256(path),
        pred_array_sha256=array_sha256(pred),
        metrics=metrics,
        pytc_bench_version=__version__,
        pytc_bench_git=_git_info(),
        utc=datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
    )
    if use_nerl:
        receipt["gt_skeleton_sha256"] = {volume: record["skeleton_sha256"]}
        receipt["merge_thresholds"] = card.eval.nerl.merge_thresholds
        receipt["length_unit"] = card.eval.nerl.length_unit
    if role == "test" or save or out is not None:
        write_receipt(receipt, out)
    return receipt


def receipt_path(receipt: Receipt, out: str | Path | None = None) -> Path:
    if out is not None:
        return Path(out)
    stamp = receipt["utc"].replace(":", "").replace("-", "")
    dataset = receipt["dataset"].replace("@", "-v")
    name = f"{dataset}-{receipt['split']}-{receipt['region']}-{stamp}.json"
    return data_root() / "receipts" / name


def write_receipt(receipt: Receipt, out: str | Path | None = None) -> Path:
    path = receipt_path(receipt, out)
    path.parent.mkdir(parents=True, exist_ok=True)
    ledger = data_root() / "receipts" / "test-ledger.jsonl"
    if path.resolve() == ledger.resolve():
        raise ValueError("Cannot overwrite the test ledger with a receipt")

    def save():
        path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if receipt["split_role"] != "test" or "test_ledger_index" in receipt:
        save()
        return path

    import fcntl

    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a+", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.seek(0)
        receipt["test_ledger_index"] = 1 + sum(1 for _ in log)
        entry = {
            key: receipt[key]
            for key in (
                "dataset",
                "split",
                "utc",
                "pred_file_sha256",
                "pred_array_sha256",
                "metrics",
            )
        }
        entry["receipt_path"] = str(path.absolute())
        save()
        log.write(json.dumps(entry, allow_nan=False) + "\n")
    return path
