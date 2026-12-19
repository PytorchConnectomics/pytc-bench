from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10, installed with pytest
    import tomli as tomllib

from pytc_bench import __version__

ROOT = Path(__file__).parents[1]


def test_agent_budget():
    assert (ROOT / "AGENTS.md").stat().st_size <= 1024


def test_core_dependencies():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert sorted(project["dependencies"]) == ["h5py", "numpy", "pyyaml", "scipy"]
    assert __version__ == project["version"]
