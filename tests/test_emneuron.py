import json
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from pytc_bench.card import get_card
from pytc_bench.datasets.emneuron import prepare as em
from pytc_bench.errors import IntegrityError
from pytc_bench.verify import measure_volumes


def test_reference_layout():
    # Frozen from PyTC scripts/prepare_emneuron.py 1598f3a19f89f9ffd95bd5f063534959cb026a5d
    assert em.PLAN == {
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
    assert em.VAL == {
        "FAFB-1": "InDistribution/FAFB-1",
        "FAFB-2": "InDistribution/FAFB-2",
        "FIB25-1": "InDistribution/FIB25-1",
        "FIB25-2": "InDistribution/FIB25-2",
        "Kstr": "InDistribution/Kstr",
        "Harris": "OutofDistribution/Harris",
        "Ionsem": "OutofDistribution/Ionsem",
        "MicronsB": "OutofDistribution/Microns[B]",
    }
    assert set(em.XYZ_NM) == em.PLAN.keys() | em.VAL.keys()
    assert em.ignore_ids("J0126-sbem", 2) == em.ignore_ids("Mira-scn", 1) == [10000]
    assert em.ignore_ids("Kasthuri-atum", 1) == []


def test_card():
    card = get_card("emneuron")
    assert card.voxel_size_nm is None and card.license == "MIT"
    assert card.eval.metrics == ["are_vi"] and card.eval.ignore_label == 0
    assert card.splits["valid"].role == "test"
    assert card.splits["valid"].volumes == list(em.VAL)
    assert len(card.splits["train"].volumes) == 308
    assert set(card.splits["tune"].volumes) == {
        "j0126_v32_z1_c00",
        "kasthuri_v01_z1_c15",
        "hemibrain_v05_z1_c01",
        "cremi_v02_z1_c07",
        "axonem_m_v08_z1_c03",
        "axonem_h_v08_z1_c03",
        "mira_adwt_v02_z1_c08",
        "fib25_v01_z1_c05",
        "mira_scn_v04_z1_c05",
        "mira_fish_v03_z1_c07",
    }
    revisions = {s.name: s.hf["revision"] for s in card.sources}
    assert revisions == {
        "labeled.rar": "62df92b933550cc2a5d3849fe8543191c356f2d4",
        "valid.rar": "62df92b933550cc2a5d3849fe8543191c356f2d4",
        "Ionsem_label.h5": "9b9c25a330a3c4dbc4c1da58e5634ffd70c874c4",
    }
    for source in card.sources:
        assert source.url.endswith(f"/resolve/{source.hf['revision']}/{source.hf['path']}")
        assert len(source.sha256) == 64 and source.size > 0


def test_prepare_tree(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    root = tmp_path / "input"
    out = tmp_path / "out"
    plan = {
        "Kasthuri-atum": ("kasthuri", [1], (1, 2, 2)),
        "Hemi-brain-fib": em.PLAN["Hemi-brain-fib"],
    }
    raw = np.arange(7 * 5 * 9, dtype=np.uint8).reshape(7, 5, 9)
    lab = np.resize(np.array([121, 122, 10000, 4, 5], np.uint16), raw.shape)
    for source in plan:
        folder = root / "labeled" / source
        folder.mkdir(parents=True)
        for i in range(2):
            tifffile.imwrite(folder / f"{i}.tif", raw + i, photometric="minisblack")
            tifffile.imwrite(folder / f"{i}_MaskIns.tif", lab, photometric="minisblack")
    folder = root / "valid/OutofDistribution/Microns[B]"
    folder.mkdir(parents=True)
    for file, data in (("raw", raw), ("label", lab), ("label_0", raw)):
        tifffile.imwrite(folder / f"{file}.tif", data, photometric="minisblack")
    em._prepare_tree(root, out, plan, {"MicronsB": em.VAL["MicronsB"]})
    expected = {"MicronsB": (raw, lab, (40, 8, 8))}
    for i in range(2):
        labels = lab.astype(np.int32)
        if i == 0:
            labels[(lab == 121) | (lab == 122)] = -1
        for j, y in enumerate((slice(0, 2), slice(2, 5))):
            for k, x in enumerate((slice(0, 4), slice(4, 9))):
                expected[f"kasthuri_v{i:02d}_z1_c{j * 2 + k:02d}"] = (
                    (raw + i)[:, y, x],
                    labels[:, y, x],
                    (30, 6, 6),
                )
        for r in (1, 2, 3):
            for k, x in enumerate((slice(0, 4), slice(4, 9))):
                if i == 1 and k == 1 and r > 1:
                    continue
                expected[f"hemibrain_v{i:02d}_z{r}_c{k:02d}"] = (
                    (raw + i)[::r, :, x],
                    lab[::r, :, x],
                    (8 * r, 8, 8),
                )
    card = get_card("emneuron")
    # The reduced tiling deliberately differs from the production grid.
    measured = measure_volumes(replace(card, volumes={}), out)
    assert set(measured) == set(expected)
    for name, (img, seg, zyx) in expected.items():
        spec = measured[name]
        assert spec["voxel_size_nm"] == dict(zip("zyx", zyx))
        assert spec["fields"]["label"].get("ignore_value") == (-1 if name != "MicronsB" else None)
        for field, arr, dtype in (("image", img, np.uint8), ("label", seg, np.int32)):
            with h5py.File(out / name / f"{field}.h5") as f:
                assert f["main"].dtype == dtype and f["main"].compression == "lzf"
                np.testing.assert_array_equal(f["main"][()], arr)


def test_harris_label_merge(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    raw = np.zeros((2, 2, 2), np.uint8)
    lab = np.array([0, 15, 1043, 7, 1043, 15, 0, 1042], np.uint16).reshape(raw.shape)
    for rel in ("OutofDistribution/Harris", "OutofDistribution/Ionsem"):
        folder = tmp_path / "valid" / rel
        folder.mkdir(parents=True)
        tifffile.imwrite(folder / "raw.tif", raw, photometric="minisblack")
        tifffile.imwrite(folder / "label.tif", lab, photometric="minisblack")
    val = {name: em.VAL[name] for name in ("Harris", "Ionsem")}
    em._prepare_tree(tmp_path, tmp_path / "out", {}, val)
    merged = np.array([0, 15, 15, 7, 15, 15, 0, 1042]).reshape(raw.shape)
    for name, expected in (("Harris", merged), ("Ionsem", lab)):
        with h5py.File(tmp_path / "out" / name / "label.h5") as f:
            np.testing.assert_array_equal(f["main"][()], expected)
    tifffile.imwrite(
        tmp_path / "valid/OutofDistribution/Harris/label.tif",
        np.where(lab == 1043, 0, lab),
        photometric="minisblack",
    )
    with pytest.raises(ValueError, match="1043"):
        em._prepare_tree(tmp_path, tmp_path / "again", {}, {"Harris": em.VAL["Harris"]})


def test_corrected_label(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    raw = np.zeros((2, 2, 2), np.uint8)
    lab = np.array([0, 1, 1, 2, 2, 3, 0, 3], np.uint16).reshape(raw.shape)
    folder = tmp_path / "valid/OutofDistribution/Ionsem"
    folder.mkdir(parents=True)
    tifffile.imwrite(folder / "raw.tif", raw, photometric="minisblack")
    tifffile.imwrite(folder / "label.tif", lab, photometric="minisblack")
    fixed = np.where(lab == 3, 2, lab).astype(np.int32)
    bad = {"moved": np.roll(fixed, 1), "cut": fixed[:1], "wide": fixed.astype(np.int64)}
    for name, data in {"fixed": fixed, **bad}.items():
        with h5py.File(tmp_path / f"{name}.h5", "w") as f:
            f["main"] = data

    def run(name):
        out = tmp_path / f"out-{name}"
        corrected = {"Ionsem": tmp_path / f"{name}.h5"}
        em._prepare_tree(tmp_path, out, {}, {"Ionsem": em.VAL["Ionsem"]}, corrected)
        with h5py.File(out / "Ionsem/label.h5") as f:
            return f["main"][()]

    np.testing.assert_array_equal(run("fixed"), fixed)
    for name in bad:
        with pytest.raises(ValueError, match="upstream"):
            run(name)


@pytest.mark.parametrize("labels", [[1.25, 3.0], [-1, 2], [2**31, 0]])
def test_bad_labels(labels):
    with pytest.raises(ValueError):
        em.to_int32_labels(np.array(labels), [])


def test_resolution_mismatch(tmp_path, tiny):
    folder = tmp_path / "volumes/train"
    folder.mkdir(parents=True)
    with h5py.File(folder / "image.h5", "w") as f:
        f["main"] = np.zeros((1, 2, 3))
    spec = replace(tiny.volumes["train"], voxel_size_nm={"z": 3, "y": 2, "x": 1})
    card = replace(tiny, volumes={"train": spec}, voxel_size_nm=None)
    for z in (0, False, None, 1.5):
        (folder / "meta.json").write_text(json.dumps({"voxel_size_nm": {"z": z, "y": 2, "x": 1}}))
        with pytest.raises(ValueError if z != 1.5 else IntegrityError, match="voxel_size_nm"):
            measure_volumes(card, folder.parent)


def test_missing_extractor(monkeypatch):
    monkeypatch.delenv("PYTC_BENCH_UNRAR", raising=False)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="7zz.*unrar.*bsdtar.*PYTC_BENCH_UNRAR"):
        em._tool()


@pytest.mark.parametrize(
    "listing",
    [
        "Path = /absolute",
        "Path = dir/../evil",
        "Path = C:/drive",
        "Path = ..\\a",
        "Path = dest\nSymbolic Link = elsewhere",
        "Path = dest\nHard Link = a",
        "Path = dest\nAttributes = A lrwxrwxrwx",
        "",
    ],
)
def test_reject_before_extract(tmp_path, monkeypatch, listing):
    calls = []
    monkeypatch.setattr(em, "_tool", lambda: "7zz")

    def run(*args):
        calls.append(args)
        return listing

    monkeypatch.setattr(em, "_run", run)
    with pytest.raises(ValueError):
        em._extract(tmp_path / "test.rar", tmp_path / "unpacked")
    assert len(calls) == 1 and calls[0][1] == "l"


@pytest.mark.parametrize("kind", ["7zz", "bsdtar", "unrar"])
def test_extraction_checks(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(em, "_tool", lambda: kind)
    dest = tmp_path / "dest"

    def fake_run(tool, mode, *args):
        if mode == "-tf":
            return "valid/label.tif\n"
        if mode == "-tvf":
            return "-rw-r--r-- user group valid/label.tif\n"
        if mode == "lt":
            return "  Name: valid/label.tif\n  Type: File\n"
        if mode == "l":
            return "Path = valid/label.tif\nFolder = -\n"
        assert mode in ("-xf", "x")
        (dest / "bad").symlink_to(tmp_path)

    monkeypatch.setattr(em, "_run", fake_run)
    with pytest.raises(ValueError, match="Unsafe extracted"):
        em._extract(tmp_path / "test.rar", dest)


def test_cleanup(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(em, "_extract", lambda path, dest: calls.append((path, dest)))

    def fake_tree(root, out, corrected):
        assert corrected == {"Ionsem": Path("Ionsem_label.h5")}
        (out / "volume").mkdir()

    monkeypatch.setattr(em, "_prepare_tree", fake_tree)
    archives = ("labeled.rar", "valid.rar")
    sources = {name: Path(name) for name in (*archives, "Ionsem_label.h5")}
    em.prepare(sources, tmp_path)
    assert calls == [(sources[name], tmp_path / "_extract") for name in archives]
    assert list(tmp_path.iterdir()) == [tmp_path / "volume"]


def test_measure_needs_concrete_resolution(tiny, tmp_path):
    folder = tmp_path / "volumes/train"
    folder.mkdir(parents=True)
    with h5py.File(folder / "image.h5", "w") as f:
        f["main"] = np.zeros((1, 2, 3))
    spec = replace(tiny.volumes["train"], voxel_size_nm=dict.fromkeys("zyx", "FILL:"))
    card = replace(tiny, volumes={"train": spec}, voxel_size_nm=None)
    with pytest.raises(ValueError, match="voxel_size_nm"):
        measure_volumes(card, folder.parent)
    (folder / "meta.json").write_text(json.dumps({"voxel_size_nm": tiny.voxel_size_nm}))
    assert measure_volumes(card, folder.parent)["train"]["voxel_size_nm"] == tiny.voxel_size_nm
