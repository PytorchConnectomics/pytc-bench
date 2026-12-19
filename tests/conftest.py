import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pytc_bench.card import get_card
from pytc_bench.fetch import fetch_dataset

FIXTURES = Path(__file__).parent / "fixtures"
# Reference inputs for parity tests, set per machine:
#   PYTC_BENCH_REFS      dir holding em_erl/ (checkout at the pinned commit) and refs/
#   PYTC_BENCH_PYTC_ROOT pytorch_connectomics checkout to compare against
INPUTS = Path(os.environ["PYTC_BENCH_REFS"]) if os.getenv("PYTC_BENCH_REFS") else None
PYTC = Path(os.environ["PYTC_BENCH_PYTC_ROOT"]) if os.getenv("PYTC_BENCH_PYTC_ROOT") else None


@pytest.fixture
def require_parity():
    def require(condition, reason):
        if not condition:
            if os.getenv("PYTC_BENCH_REQUIRE_PARITY") == "1":
                pytest.fail(reason)
            pytest.skip(reason)

    return require


@pytest.fixture
def parity_module(require_parity):
    def load(name):
        top = name.split(".")[0]
        spec = importlib.util.find_spec(top)
        require_parity(spec and spec.origin, f"Missing {top}")
        roots = {"connectomics": PYTC, "em_erl": INPUTS and INPUTS / "em_erl"}
        root = roots.get(top)
        if top in roots:
            require_parity(root is not None, f"Set PYTC_BENCH_REFS/PYTC_BENCH_PYTC_ROOT for {top}")
        if root:
            # Check before importing to avoid executing an unrelated installed checkout.
            require_parity(
                Path(spec.origin).resolve().is_relative_to(root), f"{top} not from {root}"
            )
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            require_parity(False, f"Cannot import {name}: {exc}")
        if root:
            assert Path(module.__file__).resolve().is_relative_to(root)
        return module

    return load


@pytest.fixture
def inputs(require_parity):
    require_parity(INPUTS is not None, "Set PYTC_BENCH_REFS")
    return INPUTS


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    root = tmp_path / "cache"
    monkeypatch.setenv("PYTC_BENCH_DATA", str(root))
    monkeypatch.delenv("PYTC_BENCH_CARDS", raising=False)
    monkeypatch.delenv("FAIL_PREPARE", raising=False)
    return root


@pytest.fixture
def cli():
    def run(*args, code=0):
        result = subprocess.run(
            [sys.executable, "-m", "pytc_bench", *map(str, args)],
            check=False,
            text=True,
            capture_output=True,
        )
        assert result.returncode == code, (result.stdout, result.stderr)
        if code:
            assert result.stderr and "Traceback" not in result.stderr
        return result.stdout.strip()

    return run


@pytest.fixture
def local_source():
    return FIXTURES / "labels.txt"


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setenv("PYTC_BENCH_CARDS", str(FIXTURES / "cards"))
    monkeypatch.syspath_prepend(str(FIXTURES))
    paths = [os.environ.get("PYTHONPATH"), str(FIXTURES)]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, paths)))
    return get_card("tiny")


@pytest.fixture
def prepared(tiny, local_source):
    fetch_dataset(tiny, source_files={local_source.name: local_source})
    return tiny
