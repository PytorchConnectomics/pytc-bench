"""Convert only the public SNEMI volumes to canonical ZYX HDF5."""

from pathlib import Path
from zipfile import ZipFile

import h5py


def prepare(sources: dict[str, Path], tmp_dir: Path) -> None:
    try:
        import tifffile
    except ImportError as exc:
        raise ImportError("SNEMI preparation needs pip install 'pytc-bench[prepare]'") from exc

    # Explicit allowlist. The mirror also contains a held-out label file.
    members = {
        "train-input.tif": "train/image.h5",
        "train-labels.tif": "train/label.h5",
        "test-input.tif": "test/image.h5",
    }
    with ZipFile(sources["snemi.zip"]) as archive:
        for name, relative in members.items():
            with archive.open(name) as stream:
                array = tifffile.imread(stream)
            if array.ndim != 3:
                raise ValueError(f"{name}: expected ZYX, got {array.shape}")
            dest = tmp_dir / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(dest, "w") as out:
                out.create_dataset("main", data=array, compression="gzip", track_times=False)
