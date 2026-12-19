import io
import os
from zipfile import ZipFile

import h5py
import numpy as np
import pytest

from pytc_bench.card import get_card
from pytc_bench.datasets.snemi.prepare import prepare
from pytc_bench.fetch import fetch_dataset
from pytc_bench.verify import verify_dataset


def test_synthetic_zip(tmp_path, monkeypatch):
    import tifffile

    path = tmp_path / "snemi.zip"
    out = tmp_path / "out"
    public = {
        "train-input.tif": ("train/image.h5", 11),
        "train-labels.tif": ("train/label.h5", 12),
        "test-input.tif": ("test/image.h5", 13),
    }
    hidden = np.arange(60000, 60060, dtype=np.uint16).reshape(3, 4, 5)
    with ZipFile(path, "w") as archive:
        for name, (_, value) in public.items():
            image = io.BytesIO()
            tifffile.imwrite(image, np.full_like(hidden, value), photometric="minisblack")
            archive.writestr(name, image.getvalue())
        labels = io.BytesIO()
        with h5py.File(labels, "w") as f:
            f["main"] = hidden
        archive.writestr("test-labels.h5", labels.getvalue())

    original = ZipFile.open

    def guard(self, name, *args, **kwargs):
        assert name in public
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", guard)
    prepare({path.name: path}, out)
    assert {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()} == {
        dest for dest, _ in public.values()
    }
    for dest, value in public.values():
        with h5py.File(out / dest) as f:
            assert list(f) == ["main"] and f["main"].compression == "gzip"
            a = f["main"][()]
            assert np.array_equal(a, np.full_like(hidden, value))
            assert not np.isin(a, hidden).any()


def test_rejects_2d_tiff(tmp_path):
    import tifffile

    path = tmp_path / "snemi.zip"
    image = io.BytesIO()
    tifffile.imwrite(image, np.zeros((5, 6), dtype=np.uint8))
    with ZipFile(path, "w") as archive:
        archive.writestr("train-input.tif", image.getvalue())
    with pytest.raises(ValueError, match="ZYX"):
        prepare({path.name: path}, tmp_path / "out")


@pytest.mark.slow
def test_real_zip():
    path = os.getenv("PYTC_BENCH_SNEMI_ZIP")
    if not path:
        pytest.skip("set PYTC_BENCH_SNEMI_ZIP to the real SNEMI archive")
    card = get_card("snemi")
    assert fetch_dataset(card, source_files={"snemi.zip": path})["status"] == "prepared"
    result = verify_dataset(card, deep=True)
    assert result["ok"], result
    assert len(result["files"]) == 3
    for volume, spec in card.volumes.items():
        for field in spec.fields.values():
            assert result["files"][f"{volume}/{field.file}"]["array_sha256"] == field.array_sha256
