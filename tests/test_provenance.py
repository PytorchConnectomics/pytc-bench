import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from pytc_bench.hashing import file_sha256
from pytc_bench.metrics import rand
from pytc_bench.metrics.regions import gc_snemi_crop


def _function_body_text(path, name):
    """Source text of the function ``name`` in ``path``, from its first body line on."""
    source = path.read_text()
    node = next(
        n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    lines = source.splitlines()[node.body[0].lineno - 1 : node.end_lineno]
    return "\n".join(lines).rstrip()


def test_arand_source(inputs, require_parity):
    path = inputs / "refs/pytc_20e8746_evaluate.py"
    require_parity(path.exists(), f"Missing {path}")
    assert file_sha256(path) == "9f2ab23e98db4014cdd95a2f14004ed0e46071b7f79e93fe2d7c87aa000f3bdf"
    ours = _function_body_text(Path(rand.__file__), "_adapted_rand_20e8746")
    assert ours == _function_body_text(path, "adapted_rand")


@pytest.mark.parametrize("shape", [(100, 1024, 1024), (99, 93, 110), (5, 7, 7), (13, 40, 100)])
def test_gc_reference_slice(inputs, require_parity, shape):
    path = inputs / "refs/snemi3d-gc_evaluation.py"
    require_parity(path.exists(), f"Missing {path}")
    assert file_sha256(path) == "ff11f13dee7e899ff7b9b2e797b30f1c5e938be6b66a660fc08c59c634aac69d"
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "Snemi3d"
    )
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "slice")
    namespace = {"math": math}
    code = compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec")
    exec(code, namespace)  # noqa: S102 - only the method from the SHA-256 checked file

    class SliceRecorder:
        def __init__(self):
            self.shape = shape

        def __getitem__(self, bounds):
            return bounds

    evaluator = SimpleNamespace(ground_truth=SliceRecorder(), input=SliceRecorder())
    namespace["slice"](evaluator)
    assert evaluator.ground_truth == evaluator.input == gc_snemi_crop(shape)
