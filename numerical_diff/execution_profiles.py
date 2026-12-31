from __future__ import annotations

from collections.abc import Mapping
from types import ModuleType
from typing import Any

import numpy as np


_BIASED_NUMPY_OPERATORS = {
    "divide",
    "exp",
    "matmul",
    "max",
    "mean",
    "sin",
    "sqrt",
    "sum",
}


def validate_execution_profile(profile: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if profile is None:
        return None
    result = dict(profile)
    kind = result.get("kind")
    if kind == "numpy_exp_relative_error":
        error = float(result.get("relative_error", 0.0))
        if not np.isfinite(error) or error <= -1.0:
            raise ValueError("relative_error must be finite and greater than -1")
        return {"kind": kind, "relative_error": error}
    if kind == "numpy_operator_bias":
        operator = result.get("operator")
        if operator not in _BIASED_NUMPY_OPERATORS:
            raise ValueError(
                f"operator must be one of {sorted(_BIASED_NUMPY_OPERATORS)}"
            )
        relative_error = float(result.get("relative_error", 0.0))
        absolute_error = float(result.get("absolute_error", 0.0))
        if not np.isfinite(relative_error) or relative_error <= -1.0:
            raise ValueError("relative_error must be finite and greater than -1")
        if not np.isfinite(absolute_error):
            raise ValueError("absolute_error must be finite")
        if relative_error == 0.0 and absolute_error == 0.0:
            raise ValueError("operator bias must be nonzero")
        return {
            "kind": kind,
            "operator": operator,
            "relative_error": relative_error,
            "absolute_error": absolute_error,
        }
    raise ValueError(f"unsupported execution profile: {kind}")


def install_python_execution_profile(namespace: dict[str, Any], profile: Mapping[str, Any] | None) -> None:
    checked = validate_execution_profile(profile)
    if checked is None:
        return
    for name, value in list(namespace.items()):
        if isinstance(value, ModuleType) and value is np:
            namespace[name] = _NumpyProfile(checked)


class _NumpyProfile:
    def __init__(self, profile: dict[str, Any]) -> None:
        self._profile = profile

    def __getattr__(self, name: str) -> Any:
        if self._profile["kind"] == "numpy_exp_relative_error" and name == "exp":
            return self._biased_operator("exp")
        if (
            self._profile["kind"] == "numpy_operator_bias"
            and name == self._profile["operator"]
        ):
            return self._biased_operator(name)
        return getattr(np, name)

    def _biased_operator(self, name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            result = getattr(np, name)(*args, **kwargs)
            value = np.asarray(result)
            scale = np.asarray(
                1.0 + self._profile["relative_error"], dtype=value.dtype
            )
            offset = np.asarray(
                self._profile.get("absolute_error", 0.0), dtype=value.dtype
            )
            return value * scale + offset

        return call
