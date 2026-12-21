import os

import pytest
import yaml

from pytc_bench.card import CardError, discover_cards, get_card, validate_card


def test_packaged_cards():
    cards = discover_cards()
    assert set(cards) == {"snemi", "emneuron", "nisb_base", "zebrafinch"}
    assert cards["snemi"].status == "ready"
    for name in ("emneuron", "nisb_base"):
        card = cards[name]
        assert card.status == ("draft" if "FILL:" in str(card.to_dict()) else "ready")
        assert card.prepare and card.card_dir.name == name
        assert set(card.volumes) == {v for split in card.splits.values() for v in split.volumes}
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
    return get_card("snemi").to_dict()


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
    (path / "card.yaml").write_text(yaml.safe_dump(tiny.to_dict()))
    monkeypatch.setenv(
        "PYTC_BENCH_CARDS", os.environ["PYTC_BENCH_CARDS"] + os.pathsep + str(tmp_path)
    )
    with pytest.raises(CardError, match="duplicate id"):
        discover_cards()


@pytest.mark.parametrize("thresholds", [[], [0, 0], [-1], [1.5], [False], ["FILL:"]])
def test_invalid_thresholds(tiny, thresholds):
    raw = get_card("branches").to_dict()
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
    raw = get_card("branches").to_dict()
    change(raw["volumes"]["public"]["fields"])
    with pytest.raises(CardError, match=match):
        validate_card(raw)


def test_mixed_resolutions(raw):
    resolution = raw["voxel_size_nm"]
    raw["voxel_size_nm"] = None
    raw["eval"]["metrics"] = ["are_vi"]
    raw["volumes"]["train"]["voxel_size_nm"] = resolution
    with pytest.raises(CardError, match="volumes.test.voxel_size_nm"):
        validate_card(raw)
    raw["volumes"]["test"]["voxel_size_nm"] = dict(resolution, z=60)
    assert validate_card(raw).resolution("test")["z"] == 60
    raw["eval"]["ignore_label"] = 1
    with pytest.raises(CardError, match="ignore_label"):
        validate_card(raw)


def test_objects_source_schema(raw):
    src = raw["sources"][0]
    src.update(objects="objects/train.json.gz")
    with pytest.raises(CardError, match="cannot combine"):
        validate_card(raw)
    del src["hf"]
    for url in ("file:///tmp/", "http://example.org/", "https://example.org/no-slash"):
        src.update(url=url)
        with pytest.raises(CardError, match="HTTPS"):
            validate_card(raw)
    src.update(url="https://example.org/")
    assert validate_card(raw).sources[0].objects == "objects/train.json.gz"
    for value in ("../train.gz", "/abs", "a\\b", "a//b", "a/./x"):
        src.update(objects=value)
        with pytest.raises(CardError, match="objects"):
            validate_card(raw)
