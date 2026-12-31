from __future__ import annotations

import builtins
from pathlib import Path

import numpy as np

from numerical_diff.compare import CompareRequest, _call_fn, sample_input


def _request(left_path: str, right_path: str, *, samples: int = 3) -> CompareRequest:
    return CompareRequest(
        left_path=left_path,
        right_path=right_path,
        function_name="kernel",
        num_samples=samples,
        input_shape=[3, 2],
        rtol=1e-5,
        atol=1e-7,
    )


def test_compare_request_preserves_sampling_config() -> None:
    req = _request("left.py", "right.py", samples=5)

    assert req.left_path == "left.py"
    assert req.right_path == "right.py"
    assert req.function_name == "kernel"
    assert req.num_samples == 5
    assert req.input_shape == [3, 2]
    assert req.rtol == 1e-5
    assert req.atol == 1e-7
    assert req.method == "brute_force_intervention"


def test_sample_input_is_deterministic_for_same_seed() -> None:
    left = sample_input([2, 2], seed=7)
    right = sample_input([2, 2], seed=7)

    np.testing.assert_array_equal(left, right)
    assert left.shape == (2, 2)
    assert left.dtype == np.float64


def test_numpy_only_call_does_not_import_torch(monkeypatch) -> None:
    def kernel(x: np.ndarray) -> np.ndarray:
        return x * x

    real_import = builtins.__import__

    def blocked_import(name: str, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("blocked torch import")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    result = _call_fn(kernel, np.array([2.0, 3.0]))

    np.testing.assert_allclose(result, np.array([4.0, 9.0]))


def test_missing_callable_fails_in_comparison(write_module, tmp_path: Path) -> None:
    import pytest
    from numerical_diff.trace_compare import compare_trace

    path = write_module(tmp_path / "impl.py", "def other(x): return x\n")
    with pytest.raises(AttributeError, match="kernel"):
        compare_trace(_request(path, path))
