"""Python input generation and invocation. Keep existing request imports stable."""

from __future__ import annotations

import inspect
from typing import Callable

import numpy as np

from .models import CompareRequest
from .values import _as_numpy


def _wants_torch_tensor(fn: Callable[..., object]) -> bool:
    params = list(inspect.signature(fn).parameters.values())
    if not params:
        return False
    ann = params[0].annotation
    if isinstance(ann, str):
        return ann.endswith("Tensor")
    if ann is inspect.Signature.empty:
        return False
    return getattr(ann, "__name__", "") == "Tensor"


def _call_fn(fn: Callable[..., object], x: np.ndarray) -> object:
    if _wants_torch_tensor(fn):
        import torch

        return fn(torch.from_numpy(x))
    return fn(x)


def sample_input(shape: list[int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0, scale=1.0, size=tuple(shape))
