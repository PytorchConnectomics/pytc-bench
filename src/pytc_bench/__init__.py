"""EM segmentation benchmarks."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pytc-bench")
except PackageNotFoundError:  # Uninstalled source checkout
    __version__ = "0.3.0"
