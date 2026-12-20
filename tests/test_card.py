import os
from dataclasses import asdict

import pytest
import yaml

from pytc_bench.card import CardError, discover_cards, get_card, validate_card


def test_packaged_cards():
    cards = discover_cards()
    assert set(cards) == {"snemi", "emneuron", "nisb_base", "zebrafinch"}
    assert cards["snemi"].status == "ready"
    assert cards["emneuron"].status == cards["nisb_base"].status == "draft"
    assert cards["nisb_base"].voxel_size_nm == {"z": 20, "y": 9, "x": 9}
    assert cards["nisb_base"].splits["test"].role == "test"
    assert cards["snemi"].version == 1
    assert [
        field.array_sha256
        for volume in cards["snemi"].volumes.values()
        for field in volume.fields.values()
    ] == [
        "58e850c38d342b318db60ef4769f19c3c790c34f3315c9983c5067b2f69c956e",
        "6b83cbc693ac97a8eed335bcda79a07dbab80842b33aba76ca4144dce776999f",
        "0f5d0bfa96ec68d6400e4881f358435d4dabe840c5ac0b33eadc8f71e2c76e73",
    ]


@pytest.fixture
def raw():
    return asdict(get_card("snemi"))


@pytest.mark.parametrize("field", ["label", "skeleton"])
def test_heldout_annotations(raw, field):
    label = raw["volumes"]["train"]["fields"]["label"]
    raw["volumes"]["test"]["fields"][field] = (
        label
        if field == "label"
        else {
            "file": "skeleton.h5",
            "count": 1,
            "nodes": 2,
            "skeleton_sha256": "a" * 64,
        }
    )
    with pytest.raises(CardError, match="heldout"):
        validate_card(raw)


@pytest.mark.parametrize(
    "change,path",
    [
        (lambda c: c.update(title="unverified FILL: paper"), "title"),
        (lambda c: c.update(extra=True), "extra"),
        (lambda c: c.update(version=True), "version"),
        (lambda c: c.pop("heldout"), "heldout"),
        (lambda c: c["splits"]["test"].update(role="tune"), "heldout"),
        (lambda c: c["splits"]["test"].update(role="test"), "volumes.test.fields"),
        (lambda c: c["eval"].update(metrics=["nerl"]), "eval.nerl"),
        (lambda c: c["volumes"]["train"].update(offset_zyx=[0, 1]), "offset_zyx"),
        (lambda c: c["volumes"]["train"].update(offset_zyx=[0, 1, True]), "offset_zyx"),
        (
            lambda c: c["volumes"]["train"]["fields"]["label"].update(ignore_value=1.5),
            "ignore_value",
        ),
        (lambda c: c["voxel_size_nm"].pop("z"), "voxel_size_nm.z"),
        (lambda c: c["voxel_size_nm"].update(y=0), "voxel_size_nm.y"),
        (lambda c: c["splits"]["train"].update(volumes=["unknown"]), "splits.train.volumes"),
        (lambda c: c["eval"].update(default_region="missing"), "eval.default_region"),
        (lambda c: c["eval"]["regions"]["gc"].update(typo=1), "eval.regions.gc.typo"),
        (lambda c: c["sources"][0].pop("hf"), "sources.0.hf"),
        (lambda c: c["sources"][0]["hf"].update(revision="main"), "sources.0.hf.revision"),
        (lambda c: c["sources"][0]["hf"].update(revision="f" * 40), "sources.0.url"),
        (lambda c: c["sources"][0].pop("size"), "sources.0.size"),
        (lambda c: c["sources"][0].update(sha256="bad"), "sources.0.sha256"),
        (lambda c: c["sources"][0].update(name="../file"), "sources.0.name"),
        (lambda c: c["volumes"]["train"]["fields"]["label"].update(shape=[1, 2]), "label.shape"),
        (lambda c: c["heldout"]["submission"].update(dtype_kind="float"), "dtype_kind"),
        (
            lambda c: c["eval"]["regions"]["gc"].update(
                zyx_slice=[[25, 75], [97, 928], [97, 1025]]
            ),
            "eval.regions.gc.zyx_slice",
        ),
    ],
)
def test_schema_rejections(raw, change, path):
    change(raw)
    with pytest.raises(CardError) as exc:
        validate_card(raw)
    assert path in exc.value.path


@pytest.mark.parametrize("ref", ["main", "branch", "abc123"])
@pytest.mark.parametrize("with_hf", [True, False])
def test_unpinned_url(raw, ref, with_hf):
    src = raw["sources"][0]
    src["url"] = src["url"].replace(src["hf"]["revision"], ref)
    if not with_hf:
        src.pop("hf")
        src["url"] = src["url"].replace("huggingface.co", "example.org")
    with pytest.raises(CardError, match="sources.0.url"):
        validate_card(raw)


def test_duplicate_ids_across_extra_roots(tiny, tmp_path, monkeypatch):
    path = tmp_path / "tiny"
    path.mkdir()
    (path / "card.yaml").write_text(yaml.safe_dump(asdict(tiny)))
    monkeypatch.setenv(
        "PYTC_BENCH_CARDS", os.environ["PYTC_BENCH_CARDS"] + os.pathsep + str(tmp_path)
    )
    with pytest.raises(CardError, match="duplicate id"):
        discover_cards()


@pytest.mark.parametrize("thresholds", [[], [0, 0], [-1], [1.5], [False], ["FILL:"]])
def test_invalid_thresholds(tiny, thresholds):
    raw = asdict(get_card("branches"))
    raw["eval"]["nerl"]["merge_thresholds"] = thresholds
    with pytest.raises(CardError, match="merge_thresholds"):
        validate_card(raw)


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda f: f["image"]["remote"].update(url="gs://bucket"), "url"),
        (lambda f: f["image"]["remote"].update(mip=-1), "mip"),
        (lambda f: f["image"]["remote"].update(other=True), "unknown key"),
        (lambda f: f["image"].update(file="image.h5"), "unknown key"),
        (lambda f: f.update(label=f.pop("image")), "only images"),
        (lambda f: f["skeleton"].update(count=0), "count"),
        (lambda f: f["skeleton"].update(nodes=True), "nodes"),
        (lambda f: f["skeleton"].update(skeleton_sha256="abc"), "skeleton_sha256"),
        (lambda f: f["skeleton"].update(dtype="int64"), "unknown key"),
        (lambda f: f.pop("skeleton"), "test requires"),
    ],
)
def test_invalid_skeleton_or_remote(tiny, change, match):
    raw = asdict(get_card("branches"))
    change(raw["volumes"]["public"]["fields"])
    with pytest.raises(CardError, match=match):
        validate_card(raw)
