"""Orchestrate comparisons and assemble the public result."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import defaults
from .backends import backend_session, external_range, language_for
from .compare import sample_input
from .execution_profiles import validate_execution_profile
from .instrument import compilation_session, python_range, run_side
from .intervention import _align_trace
from .metrics import _array_error, values_close
from .models import CompareRequest, TraceCompareResult
from .sequence_diff import alignment_equivalent, max_alignment_error
from .values import _as_numpy, _preview


def compare_trace(req: CompareRequest) -> TraceCompareResult:
    with backend_session(), compilation_session():
        return _compare_trace(req)


def _compare_trace(req: CompareRequest) -> TraceCompareResult:
    req.validate()
    for side in ("left", "right"):
        dtype = getattr(req, side + "_dtype")
        if dtype not in {"float16", "float32", "float64"}:
            raise ValueError(f"Unsupported {side} input dtype: {dtype}")
        if dtype != "float64" and language_for(getattr(req, side + "_path")) != "python":
            raise ValueError("Configurable input precision currently requires a Python target")
        profile = validate_execution_profile(getattr(req, side + "_execution_profile"))
        if profile is not None and language_for(getattr(req, side + "_path")) != "python":
            raise ValueError("Execution profiles currently require a Python target")
    if req.input_values is not None and len(req.input_values) != req.num_samples:
        raise ValueError("input_values must contain exactly num_samples inputs")
    if req.method not in defaults.METHODS:
        raise ValueError(f"unsupported trace comparison method: {req.method}")

    max_abs_error = 0.0
    max_rel_error = 0.0
    counterexample: int | None = None
    trace_divergence: int | None = None
    left_steps = 0
    right_steps = 0
    output_abs = output_rel = 0.0
    samples = []

    for i in range(req.num_samples):
        x = (sample_input(req.input_shape, seed=req.seed + i) if req.input_values is None else
             np.asarray(_as_numpy(req.input_values[i]), dtype=np.float64))
        if list(x.shape) != req.input_shape:
            raise ValueError(f"Input {i} has shape {list(x.shape)}, expected {req.input_shape}")
        left_trace = run_side(req, x, "left")
        right_trace = run_side(req, x, "right")
        left_steps = len(left_trace)
        right_steps = len(right_trace)

        intervention: dict = {}
        search = {"attempted": 0, "succeeded": 0, "failed": 0, "skipped_shape": 0}
        ops = _align_trace(req, x, left_trace, right_trace, intervention, search)
        left, right = _last_return_value(left_trace), _last_return_value(right_trace)
        equal = values_close(left, right, req.rtol, req.atol)
        worst = {} if req.collect_details else None
        absolute, relative = _array_error(left, right, worst)
        output_abs, output_rel = max(output_abs, absolute), max(output_rel, relative)
        alignment = None
        if req.collect_details:
            detail = _sample_detail(i, ops, intervention, search, left, right, equal,
                                    absolute, relative, worst)
            samples.append(detail)
            alignment = detail["alignment"]
        abs_e, rel_e = max_alignment_error(ops, alignment)
        max_abs_error = max(max_abs_error, abs_e)
        max_rel_error = max(max_rel_error, rel_e)

        if not alignment_equivalent(ops) and trace_divergence is None:
            trace_divergence = i

        if not equal:
            counterexample = i
            break

    checked = counterexample + 1 if counterexample is not None else req.num_samples
    return TraceCompareResult(
        equivalent=counterexample is None,
        trace_equivalent=trace_divergence is None,
        samples_checked=checked,
        max_abs_error=max_abs_error,
        max_rel_error=max_rel_error,
        counterexample_sample=counterexample,
        trace_divergence_sample=trace_divergence,
        trace_steps_left=left_steps,
        trace_steps_right=right_steps,
        samples=samples,
        output_max_abs_error=output_abs, output_max_rel_error=output_rel,
        function_ranges={"left": _function_range(req.left_path, req.function_name),
                         "right": _function_range(req.right_path, req.function_name)},
        languages={"left": language_for(req.left_path), "right": language_for(req.right_path)},
    )


def _function_range(file_path: str, name: str) -> dict:
    if Path(file_path).suffix.lower() != ".py":
        return external_range(file_path, name)
    return python_range(file_path, name)


def _sample_detail(index, ops, intervention, search, left, right, equal, absolute, relative, worst):
    return {
        "index": index, "intervention": intervention or None, "search": search,
        "original_outputs": {
            "left": _preview(left), "right": _preview(right), "equivalent": equal,
            "max_abs_error": absolute, "max_rel_error": relative,
            "largest_difference": worst or None,
        },
        "alignment": [{"tag": op.tag.value, "left": _step_detail(op.left),
                       "right": _step_detail(op.right)} for op in ops],
    }


def _step_detail(step) -> dict | None:
    if step is None:
        return None
    value = np.asarray(step.value)
    return {"line": step.line, "kind": step.kind, "shape": list(value.shape),
            "dtype": step.dtype_name,
            "value": _preview(value)}


def _last_return_value(trace: list) -> object:
    for step in reversed(trace):
        if step.kind == "return":
            return step.value
    raise RuntimeError("target function did not produce a traced return value")
