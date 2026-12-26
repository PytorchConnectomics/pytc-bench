"""Prepare the supervised SegNeuron training chunks and paper evaluation volumes."""

import json
import os
import re
import shutil
import subprocess
from itertools import pairwise, product
from pathlib import Path, PureWindowsPath

import h5py
import numpy as np

# Layout and label conversion from PyTC scripts/prepare_emneuron.py
# at 1598f3a19f89f9ffd95bd5f063534959cb026a5d.
# source dir -> (short name, z-strides, per-volume tiling (nz, ny, nx))
PLAN = {
    "J0126-sbem": ("j0126", [1], (1, 1, 1)),
    "Kasthuri-atum": ("kasthuri", [1], (1, 4, 4)),
    "Hemi-brain-fib": ("hemibrain", [1, 2, 3], (1, 1, 2)),
    "CREMI-sstem": ("cremi", [1], (2, 2, 2)),
    "AxonEM[M]-sstem": ("axonem_m", [1], (1, 2, 2)),
    "AxonEM[H]-atum": ("axonem_h", [1], (1, 2, 2)),
    "Mira-adwt": ("mira_adwt", [1], (1, 3, 3)),
    "Fib-25-fib": ("fib25", [1, 2, 3], (3, 2, 1)),
    "Mira-scn": ("mira_scn", [1], (1, 2, 3)),
    "Mira-fish": ("mira_fish", [1], (1, 2, 4)),
}

VAL = {
    "FAFB-1": "InDistribution/FAFB-1",
    "FAFB-2": "InDistribution/FAFB-2",
    "FIB25-1": "InDistribution/FIB25-1",
    "FIB25-2": "InDistribution/FIB25-2",
    "Kstr": "InDistribution/Kstr",
    "Harris": "OutofDistribution/Harris",
    "Ionsem": "OutofDistribution/Ionsem",
    "MicronsB": "OutofDistribution/Microns[B]",
}

# Ground truth corrections, {id: id it belongs to}. Upstream splits one Harris
# neuron into 15 and 1043 (Donglai Wei, 2026-12-26). New in card version 2.
VAL_MERGE = {"Harris": {1043: 15}}

# Whole corrected labels, {volume: source name}. New in card version 3.
VAL_LABEL = {"Ionsem": "Ionsem_label.h5"}


def ignore_ids(source: str, vol: int) -> list[int]:
    if source in ("J0126-sbem", "Mira-scn"):
        return [10000]
    if source == "Kasthuri-atum" and vol == 0:
        return [121, 122]
    return []


def to_int32_labels(lab: np.ndarray, ignore: list[int]) -> np.ndarray:
    if lab.dtype.kind == "f" and not np.all(lab == np.round(lab)):
        raise ValueError("non-integer float labels")
    if lab.min() < 0 or lab.max() > np.iinfo(np.int32).max:
        raise ValueError(f"label range {lab.min()}..{lab.max()} does not fit int32 >= 0")
    out = lab.astype(np.int32)
    for i in ignore:
        out[out == i] = -1
    return out


def bounds(n: int, parts: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, n, parts + 1).round().astype(int)
    return list(pairwise(edges))


# SegNeuron, MICCAI 2024, Table 1 and section 3. XYZ nm, mapped by labeled
# voxel counts (run D task.md). CREMI -> FAFB is inferred by elimination.
XYZ_NM = {
    "J0126-sbem": (9, 9, 20),
    "Kasthuri-atum": (6, 6, 30),
    "Hemi-brain-fib": (8, 8, 8),
    "CREMI-sstem": (8, 8, 40),
    "AxonEM[M]-sstem": (8, 8, 40),
    "AxonEM[H]-atum": (8, 8, 30),
    "Mira-adwt": (8, 8, 50),
    "Fib-25-fib": (8, 8, 8),
    "Mira-scn": (8, 8, 40),
    "Mira-fish": (8, 8, 30),
    "FAFB-1": (8, 8, 40),
    "FAFB-2": (8, 8, 40),
    "FIB25-1": (8, 8, 8),
    "FIB25-2": (8, 8, 8),
    "Kstr": (6, 6, 30),
    "Harris": (6, 6, 50),
    "Ionsem": (8, 8, 20),
    "MicronsB": (8, 8, 40),
}


def _tool():
    override = os.getenv("PYTC_BENCH_UNRAR")
    for name in [override] if override else ["7zz", "7z", "7za", "unrar", "bsdtar"]:
        if exe := shutil.which(name):
            return exe
    raise RuntimeError(
        "Install 7zz, 7z, 7za, unrar or bsdtar with RAR5 support, "
        "or set PYTC_BENCH_UNRAR to its executable path"
    )


def _run(*args):
    result = subprocess.run(
        args,
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed: {(result.stderr or result.stdout)[-1000:]}")
    return result.stdout


def _validate_entry(name):
    if (
        not name
        or name.startswith("/")
        or PureWindowsPath(name).drive
        or "\\" in name
        or ".." in name.split("/")
        or "\x00" in name
    ):
        raise ValueError(f"Unsafe archive path {name!r}")


def _check_listing(text, *, unrar=False):
    sep = ":" if unrar else " = "
    name_key = "Name" if unrar else "Path"
    count = 0
    for line in text.splitlines():
        key, found, value = line.strip().partition(sep)
        if not found:
            continue
        value = value.strip()
        if key == name_key:
            _validate_entry(value)
            count += 1
        elif (
            "link" in key.lower()
            and value not in ("", "-")
            or key == "Type"
            and value.lower() not in ("file", "directory")
            or key == "Attributes"
            and re.search(r"(?:^|\s)l[rwx-]{9}", value)
        ):
            raise ValueError(f"Unsafe archive link or special entry: {line}")
    if not count:
        raise ValueError("No archive entries listed")


def _extract(archive: Path, dest: Path):
    exe = _tool()
    kind = Path(exe).name
    archive, dest = archive.resolve(), dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if kind == "bsdtar":
        names = _run(exe, "-tf", archive).splitlines()
        details = _run(exe, "-tvf", archive).splitlines()
        if not names or len(names) != len(details):
            raise ValueError("Inconsistent archive listing")
        for name, row in zip(names, details):
            _validate_entry(name)
            if not row.startswith(("-", "d")) or " link to " in row:
                raise ValueError(f"Unsafe archive link or special entry: {row}")
        _run(exe, "-xf", archive, "-C", dest, "--no-same-owner")
    elif kind == "unrar":
        _check_listing(_run(exe, "lt", "-p-", archive), unrar=True)
        _run(exe, "x", "-p-", "-y", "-o-", archive, str(dest) + "/")
    else:
        _check_listing(_run(exe, "l", "-slt", "-ba", "-p-", "--", archive))
        _run(exe, "x", "-y", "-p-", f"-o{dest}", "--", archive)
    for path in dest.rglob("*"):
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(dest)
            or not (path.is_dir() or (path.is_file() and path.stat().st_nlink == 1))
        ):
            raise ValueError(f"Unsafe extracted entry {path}")


def _write(folder, image, label, source, stride=1):
    if image.dtype != np.uint8 or image.shape != label.shape or image.ndim != 3:
        raise ValueError(f"{folder.name}: raw {image.dtype}{image.shape} vs label {label.shape}")
    folder.mkdir(parents=True)
    for name, array in (("image", image), ("label", label)):
        with h5py.File(folder / f"{name}.h5", "w") as dest:
            dest.create_dataset(
                "main", data=np.ascontiguousarray(array), compression="lzf", track_times=False
            )
    x, y, z = XYZ_NM[source]
    meta = {"voxel_size_nm": {"z": z * stride, "y": y, "x": x}}
    if source in PLAN:
        meta["ignore_value"] = {"label": -1}
    (folder / "meta.json").write_text(json.dumps(meta) + "\n")


def _corrected_label(path, upstream):
    with h5py.File(path) as f:
        label = f["main"][()]
    if label.dtype != np.int32 or label.shape != upstream.shape:
        raise ValueError(f"{path}: {label.dtype}{label.shape} vs upstream {upstream.shape}")
    if not np.array_equal(label > 0, upstream > 0):
        raise ValueError(f"{path}: foreground differs from the upstream label")
    return label


def _prepare_tree(root: Path, tmp_dir: Path, plan=PLAN, val=VAL, corrected=None):
    import tifffile

    for source, (short, ratios, tiling) in plan.items():
        folder = root / "labeled" / source
        n_vol = len(list(folder.glob("*_MaskIns.tif")))
        if not n_vol:
            raise ValueError(f"No labeled volumes for {source}")
        holdout = (n_vol - 1, int(np.prod(tiling)) - 1)
        for vol in range(n_vol):
            raw = tifffile.imread(folder / f"{vol}.tif")
            lab = tifffile.imread(folder / f"{vol}_MaskIns.tif")
            lab = to_int32_labels(lab, ignore_ids(source, vol))
            if raw.dtype != np.uint8 or raw.shape != lab.shape:
                raise ValueError(f"{source}/{vol}: raw {raw.dtype}{raw.shape} vs label {lab.shape}")
            for r in ratios:
                rr, ll = raw[::r], lab[::r]
                grid = [bounds(n, parts) for n, parts in zip(rr.shape, tiling)]
                for k, box in enumerate(product(*grid)):
                    if (vol, k) == holdout and r != 1:
                        continue
                    name = f"{short}_v{vol:02d}_z{r}_c{k:02d}"
                    crop = tuple(slice(start, end) for start, end in box)
                    _write(tmp_dir / name, rr[crop], ll[crop], source, r)

    for name, rel in val.items():
        folder = root / "valid" / rel
        raw = tifffile.imread(folder / "raw.tif")
        lab = to_int32_labels(tifffile.imread(folder / "label.tif"), [])
        for old, new in VAL_MERGE.get(name, {}).items():
            if not (lab == old).any() or not (lab == new).any():
                raise ValueError(f"{name}: label {old} or {new} is missing")
            lab[lab == old] = new
        if corrected and name in corrected:
            lab = _corrected_label(corrected[name], lab)
        _write(tmp_dir / name, raw, lab, name)


def prepare(sources: dict[str, Path], tmp_dir: Path) -> None:
    root = tmp_dir / "_extract"
    root.mkdir()
    try:
        for name in ("labeled.rar", "valid.rar"):
            _extract(sources[name], root)
        corrected = {volume: sources[name] for volume, name in VAL_LABEL.items()}
        _prepare_tree(root, tmp_dir, corrected=corrected)
    finally:
        shutil.rmtree(root)
