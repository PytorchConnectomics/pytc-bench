import json
from pathlib import Path

import pytest

from pytc_bench.errors import IntegrityError
from pytc_bench.fetch import fetch_dataset
from pytc_bench.layout import dataset_dir, field_path
from pytc_bench.verify import verify_dataset


def _snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _unchanged(root, original):
    assert _snapshot(root) == original
    assert list(root.parent.iterdir()) == [root]


def test_cli_reuse_force_and_repair(tiny, local_source, cli):
    def fetch(*args):
        return json.loads(cli("fetch", "tiny", *args, "--json"))["status"]

    assert fetch("--source-file", f"{local_source.name}={local_source}") == "prepared"
    root = dataset_dir(tiny)
    before = verify_dataset(tiny)
    assert before["ok"]
    mtimes = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    assert fetch() == "cached"
    assert mtimes == {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    assert fetch("--force") == "prepared"
    assert (root / "MANIFEST.json").stat().st_mtime_ns != mtimes[root / "MANIFEST.json"]
    after = verify_dataset(tiny)
    assert after["ok"]
    for name, record in after["files"].items():
        assert record["array_sha256"] == before["files"][name]["array_sha256"]
    field_path(tiny, "train").write_bytes(b"damaged")
    assert fetch() == "prepared"
    assert verify_dataset(tiny)["ok"]
    assert list(root.parent.iterdir()) == [root]


def test_prepare_failure_preserves_existing(prepared, monkeypatch, cli):
    root = dataset_dir(prepared)
    original = _snapshot(root)
    monkeypatch.setenv("FAIL_PREPARE", "1")
    error = json.loads(cli("fetch", "tiny", "--force", "--json", code=1))["error"]
    assert "injected prepare failure" in error["message"]
    _unchanged(root, original)


def test_verification_failure_preserves_existing(prepared, monkeypatch):
    import fixture_prepare

    root = dataset_dir(prepared)
    original = _snapshot(root)
    prepare = fixture_prepare.prepare

    def wrong(sources, tmp):
        import h5py

        prepare(sources, tmp)
        with h5py.File(tmp / "train/label.h5", "r+") as f:
            f["main"][0, 0, 0] = 9

    monkeypatch.setattr(fixture_prepare, "prepare", wrong)
    with pytest.raises(IntegrityError, match="array_sha256"):
        fetch_dataset(prepared, force=True)
    _unchanged(root, original)


def test_failed_second_rename_restores_original(prepared, monkeypatch):
    root = dataset_dir(prepared)
    original = _snapshot(root)
    inode = root.stat().st_ino
    rename = Path.rename
    moves = []

    def fail_promotion(src, dest):
        moves.append((src, dest))
        if src.name.startswith("v1.tmp-") and dest == root:
            assert not root.exists()
            assert moves[0][1].name.startswith("v1.old-")
            assert _snapshot(moves[0][1]) == original
            raise OSError("injected promotion failure")
        return rename(src, dest)

    monkeypatch.setattr(Path, "rename", fail_promotion)
    with pytest.raises(OSError, match="injected promotion failure"):
        fetch_dataset(prepared, force=True)
    assert len(moves) == 3 and moves[2] == (moves[0][1], root)
    assert root.stat().st_ino == inode
    _unchanged(root, original)
    assert verify_dataset(prepared)["ok"]
