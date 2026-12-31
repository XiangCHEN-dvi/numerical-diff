"""Shared comparison request, result and immutable observation records."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import defaults
from .values import _copy_array


@dataclass
class CompareRequest:
    left_path: str
    right_path: str
    function_name: str
    num_samples: int = defaults.NUM_SAMPLES
    input_shape: list[int] = field(default_factory=lambda: list(defaults.INPUT_SHAPE))
    rtol: float = defaults.RTOL
    atol: float = defaults.ATOL
    method: str = defaults.METHOD
    left_dtype: str = defaults.INPUT_DTYPE
    right_dtype: str = defaults.INPUT_DTYPE
    input_values: list | None = None
    left_execution_profile: dict | None = None
    right_execution_profile: dict | None = None
    seed: int = defaults.SEED
    collect_details: bool = True

    def validate(self) -> None:
        if not isinstance(self.function_name, str) or not self.function_name.strip():
            raise ValueError("function name must not be empty")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if type(self.num_samples) is not int or self.num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if not isinstance(self.input_shape, list) or any(
            type(d) is not int or d < 1 for d in self.input_shape
        ):
            raise ValueError("input dimensions must be positive integers; use [] for a scalar")
        for name, value in (("rtol", self.rtol), ("atol", self.atol)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass
class TraceCompareResult:
    equivalent: bool
    trace_equivalent: bool
    samples_checked: int
    max_abs_error: float
    max_rel_error: float
    counterexample_sample: int | None
    trace_divergence_sample: int | None
    trace_steps_left: int
    trace_steps_right: int
    samples: list[dict] = field(default_factory=list)
    function_ranges: dict = field(default_factory=dict)
    languages: dict = field(default_factory=dict)
    output_max_abs_error: float = 0.0
    output_max_rel_error: float = 0.0


@dataclass(frozen=True)
class TraceStep:
    """One executed assignment (or return) and its runtime value."""

    line: int
    value: np.ndarray
    kind: str = "assignment"
    injected: np.ndarray | None = None
    source_dtype: str | None = None

    @property
    def dtype_name(self) -> str:
        return self.source_dtype or str(self.value.dtype)

    def __post_init__(self) -> None:
        for name in ("value", "injected"):
            value = getattr(self, name)
            if value is not None:
                snapshot = _copy_array(value)
                snapshot.setflags(write=False)
                object.__setattr__(self, name, snapshot)
