import os
from dataclasses import asdict

import pytest
import yaml

from pytc_bench.card import CardError, discover_cards, get_card, validate_card


def test_packaged_cards():
    cards = discover_cards()
    assert {k: c.status for k, c in cards.items()} == {
        "snemi": "ready",
        "emneuron": "draft",
        "nisb_base": "draft",
        "zebrafinch": "draft",
    }
    assert cards["nisb_base"].voxel_size_nm == {"z": 20, "y": 9, "x": 9}


@pytest.fixture
def raw():
    return asdict(get_card("snemi"))


@pytest.mark.parametrize("field", ["label", "skeleton"])
def test_heldout_annotations(raw, field):
    label = raw["volumes"]["train"]["fields"]["label"]
    raw["volumes"]["test"]["fields"][field] = dict(label, file=f"{field}.h5")
    with pytest.raises(CardError, match="heldout"):
        validate_card(raw)


@pytest.mark.parametrize(
    "change,path",
    [
        (lambda c: c.update(title="unverified FILL: paper"), "title"),
        (lambda c: c.update(extra=True), "extra"),
        (lambda c: c.update(version=True), "version"),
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
