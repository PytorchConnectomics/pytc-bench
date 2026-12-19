import json

import h5py
import pytest

from pytc_bench.hashing import array_sha256, file_sha256
from pytc_bench.layout import dataset_dir, field_path
from pytc_bench.verify import verify_dataset


def test_verify(prepared, cli):
    result = verify_dataset(prepared)
    assert result["ok"]
    assert set(result["files"]) == {"train/image.h5", "train/label.h5"}
    assert json.loads(cli("--json", "verify", "tiny")) == result
    assert json.loads(cli("verify", "tiny", "--shallow", "--json")) == result


@pytest.mark.parametrize("failure", ["file_sha256", "array_sha256", "missing", "shape", "dtype"])
def test_corruption(prepared, cli, failure):
    path = field_path(prepared, "train", "label")
    if failure == "file_sha256":
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
    elif failure == "missing":
        path.unlink()
    else:
        with h5py.File(path, "r+") as f:
            a = f["main"][()]
            del f["main"]
            if failure == "dtype":
                a = a.astype("uint32")
            elif failure == "shape":
                a = a[:1]
            else:
                a[0, 0, 0] += 1
            f["main"] = a
        manifest = dataset_dir(prepared) / "MANIFEST.json"
        raw = json.loads(manifest.read_text())
        raw["files"]["train/label.h5"].update(
            file_sha256=file_sha256(path),
            array_sha256=array_sha256(a),
            shape=list(a.shape),
            dtype=str(a.dtype),
        )
        manifest.write_text(json.dumps(raw))

    result = verify_dataset(prepared)
    assert not result["ok"]
    assert result["files"]["train/image.h5"]["ok"]
    expected = "No such file" if failure == "missing" else failure
    assert expected in result["files"]["train/label.h5"]["error"]
    error = json.loads(cli("verify", "tiny", "--json", code=1))["error"]
    assert error["type"] == "IntegrityError" and expected in error["message"]
