import io
import json
import os
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import h5py
import numpy as np
import pytest
import yaml

from pytc_bench.card import get_card
from pytc_bench.datasets.zebrafinch import prepare
from pytc_bench.skeleton import read_skeletons, write_skeletons

ZIP = "j0126-train-33vol.zip"
REFERENCE = {
    "nerl_t0": 0.5257660402446543,
    "pred_erl_t0": 94146.74286716549,
    "gt_erl_t0": 179065.84994222195,
    "nerl_t5": 0.5380027779485205,
    "pred_erl_t5": 96337.92470462833,
    "gt_erl_t5": 179065.84994222195,
    "voi_split": 1.728621881165883,
    "voi_merge": 0.12717323572583528,
    "voi_sum": 1.8557951168917182,
}


def test_card_protocol():
    card = get_card("zebrafinch")
    assert card.version == 1 and card.license == "MIT"
    assert card.voxel_size_nm == {"z": 20, "y": 9, "x": 9}
    assert card.heldout is None
    assert {s.name for s in card.sources} == {ZIP, "valid_12_skeletons.h5", "test_50_skeletons.h5"}
    for source in card.sources:
        assert source.hf["revision"] == "df62c0fed92bec7aadb470f84d2bc4bb5b3d3f77"
        assert source.hf["path"] == source.name
        assert source.url.endswith(f"/{source.hf['revision']}/{source.name}")
    assert {s: split.role for s, split in card.splits.items()} == {
        "train": "train",
        "tune": "tune",
        "test": "test",
    }
    assert len(set(card.splits["train"].volumes)) == 33
    for name in card.splits["train"].volumes:
        fields = card.volumes[name].fields
        assert set(fields) == {"image", "label"}
        assert fields["label"].ignore_value == -1
        for field in fields.values():
            assert (field.array_sha256 != "FILL:") == (card.status == "ready")
    for split, volume in (("tune", "valid12"), ("test", "test50")):
        assert card.splits[split].volumes == [volume]
        fields = card.volumes[volume].fields
        assert set(fields) == {"image", "skeleton"}
        assert fields["image"].remote.voxel_size_nm == card.voxel_size_nm
        assert fields["image"].remote.mip == 0
    assert card.eval.nerl.merge_thresholds == [0, 5] and card.eval.nerl.length_unit == "voxel"


def _hdf5(array):
    data = io.BytesIO()
    with h5py.File(data, "w") as out:
        out["main"] = array
    return data.getvalue()


def _sources(tmp_path, failure=None):
    image = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    label = image.astype(np.uint64)
    padding = [(4, 4), (32, 32), (32, 32)]
    padded_image = np.pad(image, padding, constant_values=127)
    padded_label = np.pad(label.astype(np.int32), padding, constant_values=-1)
    if failure == "image":
        padded_image[4, 32, 32] += 1
    elif failure == "label":
        padded_label[4, 32, 32] = -1
    elif failure == "padding":
        padded_label[-1, -1, -1] = 0
    elif failure == "overflow":
        label[0, 0, 0] = 2**32
    elif failure == "shape":
        padded_label = padded_label[:-1]
    elif failure == "bbox":
        image = image[:1]
    data = {
        "im_raw/im_": _hdf5(image),
        "seg_gt/gt_": _hdf5(label),
        "im_raw_4-32-32/im_": _hdf5(padded_image),
        "seg_gt_4-32-32/gt_": _hdf5(padded_label),
    }
    with ZipFile(tmp_path / ZIP, "w", compression=ZIP_DEFLATED) as archive:
        for z in range(10, 42 if failure == "count" else 43):
            cube = f"z{z}-{z + 2}_y40-43_x50-54"
            for prefix, content in data.items():
                archive.writestr(f"{prefix}{cube}.h5", content)
            archive.writestr(f"seg_gt_4-32-32/gt_{cube}_skeleton.h5", b"not a graph")
    sources = {ZIP: tmp_path / ZIP}
    for name in ("valid_12_skeletons.h5", "test_50_skeletons.h5"):
        sources[name] = tmp_path / name
        write_skeletons(sources[name], {5: (np.array([[0, 0, 1], [0, 1, 1]]), np.array([[0, 1]]))})
    return sources


def test_prepare(tmp_path):
    folder = tmp_path / "out"
    prepare.prepare(_sources(tmp_path), folder)
    assert len(list(folder.glob("cube_*"))) == 33
    first = folder / "cube_z10-12_y40-43_x50-54"
    assert json.loads((first / "meta.json").read_text()) == {
        "offset_zyx": [6, 8, 18],
        "ignore_value": {"label": -1},
    }
    for name, dtype, context in (("image", np.uint8, 127), ("label", np.int32, -1)):
        with h5py.File(first / f"{name}.h5") as src:
            array = src["main"][()]
        assert array.dtype == dtype and array.shape == (10, 67, 68)
        assert array[0, 0, 0] == context
        np.testing.assert_array_equal(array[4:-4, 32:-32, 32:-32].ravel(), np.arange(24))
    for name in ("valid12", "test50"):
        assert set(read_skeletons(folder / name / "skeleton.h5")) == {5}


@pytest.mark.parametrize(
    "failure", ["image", "label", "padding", "overflow", "shape", "bbox", "count"]
)
def test_reject_bad_cube(tmp_path, failure):
    expected = "33 unique" if failure == "count" else "z10-12_y40-43_x50-54"
    with pytest.raises(ValueError, match=expected):
        prepare.prepare(_sources(tmp_path, failure), tmp_path / "out")


def _check_training_pairs(rows, archive):
    with ZipFile(archive) as src:
        expected = {}
        for name in src.namelist():
            match = re.fullmatch(r"im_raw_4-32-32/im_(z(\d+)-\d+_y(\d+)-\d+_x(\d+)-\d+)\.h5", name)
            if match:
                cube, z, y, x = match.groups()
                expected[f"cube_{cube}"] = [int(z) - 4, int(y) - 32, int(x) - 32]
    assert len(rows) == len(expected) == 33
    assert {row["volume"] for row in rows} == set(expected)
    for row in rows:
        assert row["split"] == row["role"] == "train"
        assert row["voxel_size_nm"] == {"z": 20, "y": 9, "x": 9}
        assert row["offset_zyx"] == expected[row["volume"]]
        assert set(row["fields"]) == {"image", "label"}
        for field in row["fields"].values():
            assert field["kind"] == "array" and field["exists"]
            assert Path(field["path"]).is_file()
        assert row["fields"]["label"]["ignore_value"] == -1


@pytest.mark.slow
def test_real_zebrafinch(cli, tmp_path, cache):
    root = os.getenv("PYTC_BENCH_ZEBRAFINCH_DIR")
    if not root:
        pytest.skip("set PYTC_BENCH_ZEBRAFINCH_DIR to the real j0126 sources and FFN LUT")
    root = Path(root)
    card = get_card("zebrafinch")
    assert card.status == "ready" and card.version == 1
    sf = []
    for source in card.sources:
        sf.extend(["--source-file", f"{source.name}={root / source.name}"])
    raw = yaml.safe_load(Path(prepare.__file__).with_name("card.yaml").read_text())
    measured = yaml.safe_load(cli("measure", card.id, *sf))
    assert measured == {"volumes": raw["volumes"]}
    cli("fetch", card.id, *sf)
    assert json.loads(cli("verify", card.id, "--json"))["ok"]
    _check_training_pairs(
        json.loads(cli("paths", card.id, "--split", "train", "--json")), root / ZIP
    )
    path = tmp_path / "nodes.h5"
    cli("nodes", card.id, "--split", "test", "--out", path)
    with h5py.File(path) as src:
        assert src["nodes_zyx"].shape == (500845, 3)
        assert src["node_skeleton_id"].shape == (500845,)
    receipt = json.loads(
        cli(
            "eval",
            card.id,
            "--split",
            "test",
            "--pred-lut",
            root / "ffn_node_lut_test_50.h5",
            "--final",
            "--json",
        )
    )
    assert receipt["test_ledger_index"] == 1
    assert len((cache / "receipts/test-ledger.jsonl").read_text().splitlines()) == 1
    metrics = receipt["metrics"]
    assert metrics["num_nodes"] == 500845 and metrics["num_skeletons"] == 50
    for key, value in REFERENCE.items():
        assert metrics[key] == pytest.approx(value, rel=1e-12)
