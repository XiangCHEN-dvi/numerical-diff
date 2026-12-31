from __future__ import annotations

import ast
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import numpy as np

from .models import TraceStep
from .values import (InvalidIntervention, _as_numpy, _coerce_like, _copy_array,
                     _same_bits, _side_input, _validate_numeric_trace)
from .runtime import target_module
from .compare import _call_fn
from .execution_profiles import install_python_execution_profile


TARGET_MODULE = "_numerical_diff_target"


_preparer = ContextVar("python_trace_preparer", default=None)


@contextmanager
def compilation_session():
    """Each comparison pins its sources, never mutable module or execution state."""
    cached = lru_cache(maxsize=None)(_compile_target)
    token = _preparer.set(cached)
    try:
        yield
    finally:
        _preparer.reset(token)
        cached.cache_clear()


def _prepare(path, name, trace_returns):
    return (_preparer.get() or _compile_target)(str(path), name, trace_returns)


def python_range(path, name):
    _, _, span = _prepare(path, name, True)
    if span is None:
        raise ValueError(f"Cannot locate source for function {name}")
    return {"start": span[0], "end": span[1]}


def _compile_target(file_path, function_name, trace_returns):
    source = Path(file_path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=file_path)
    functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == function_name]
    span = None
    if functions:
        node = functions[-1]
        span = (min([node.lineno] + [item.lineno for item in node.decorator_list]), node.end_lineno)
    # Select a prefix absent from all parsed identifiers (including import
    # aliases, pattern bindings, parameters and global declarations).
    identifiers = ast.dump(tree)
    prefix = "_nd_"
    while prefix in identifiers:
        prefix += "_"
    tree = _AssignmentInstrumenter(function_name, prefix, trace_returns=trace_returns).visit(tree)
    ast.fix_missing_locations(tree)

    code = compile(tree, file_path, "exec", dont_inherit=True)
    return code, prefix, span


def run_side(req, x, side, interventions=None):
    trace = run_traced(
        getattr(req, side + "_path"), req.function_name, _side_input(req, x, side),
        module_name=TARGET_MODULE, interventions=interventions,
        execution_profile=getattr(req, side + "_execution_profile"),
    )
    _validate_numeric_trace(trace, InvalidIntervention if interventions else ValueError)
    return trace


def run_traced(
    file_path: str,
    function_name: str,
    x: np.ndarray,
    *,
    module_name: str,
    trace_returns: bool = True,
    interventions: dict[int, np.ndarray] | None = None,
    execution_profile: dict | None = None,
) -> list[TraceStep]:
    if Path(file_path).suffix.lower() != ".py":
        from .backends import run_external
        return run_external(file_path, function_name, x, interventions=interventions,
                            trace_returns=trace_returns)
    code, prefix, _ = _prepare(file_path, function_name, trace_returns)
    with target_module(file_path, module_name) as module:
        return _execute(module, code, prefix, function_name, x, trace_returns,
                        interventions, execution_profile)


def _execute(module, code, prefix, function_name, x, trace_returns, interventions, execution_profile):
    log: list[TraceStep] = []
    applied = set()

    recording = False
    active_interventions = interventions or {}

    def snapshot(line, value, kind, replacement=None, previous=None):
        try:
            dtype = str(getattr(value, "dtype", ""))
            original = "bfloat16" if dtype in {"bfloat16", "torch.bfloat16"} else None
            array = _as_numpy(value)
            if (previous is not None and previous.source_dtype == original
                    and _same_bits(previous.value, array)):
                return previous
            if replacement is None:
                return TraceStep(line, array, kind, source_dtype=original)
            donor = _as_numpy(replacement)
            if array.shape != donor.shape:
                raise InvalidIntervention("Intervention shape mismatch")
            # Keep aliases and autograd links in the fresh replay for identity.
            identical = _same_bits(array, donor)
            live = value if identical else _coerce_like(value, donor)
            injected = array if identical else _as_numpy(live)
            # TraceStep freezes both buffers independently, including identity.
            return TraceStep(line, array, kind, injected, original), live
        except (TypeError, ValueError, OverflowError) as exc:
            if not applied:
                raise
            raise InvalidIntervention(f"Invalid trace value: {exc}") from exc

    # Defer hook errors until execution leaves the target. A target's
    # except/finally blocks must never consume a tracing or conversion error.
    hook_error = None

    def __nd_trace__(lineno: int, value: object, kind: str) -> object:
        nonlocal hook_error
        if not recording or hook_error is not None:
            return value
        trace_index = len(log)
        try:
            replacement = active_interventions.get(trace_index) if kind != "return" else None
            if replacement is None:
                log.append(snapshot(int(lineno), value, kind))
                return value
            step, live = snapshot(int(lineno), value, kind, replacement)
            log.append(step)
            applied.add(trace_index)
            return live
        except Exception as exc:
            hook_error = exc
            return value

    module.__dict__[prefix + "trace"] = __nd_trace__
    exec(code, module.__dict__)  # noqa: S102
    install_python_execution_profile(module.__dict__, execution_profile)

    fn = getattr(module, function_name)
    recording = True
    try:
        result = _call_fn(fn, _copy_array(_as_numpy(x)))
    except (MemoryError, InvalidIntervention):
        raise
    except (Exception, SystemExit) as exc:
        if not applied:
            raise
        raise InvalidIntervention(f"{type(exc).__name__}: {exc}") from exc
    finally:
        recording = False
        if hook_error is not None:
            raise hook_error
    if applied != set(active_interventions):
        raise InvalidIntervention("Intervention index was not an executed assignment")
    if trace_returns:
        # A finally block or decorator can change the result after the return
        # expression was evaluated. Use the value observed by the caller.
        if result is None:
            error = InvalidIntervention if applied else ValueError
            raise error("target function did not return a numerical value")
        for index in range(len(log) - 1, -1, -1):
            if log[index].kind == "return":
                log[index] = snapshot(log[index].line, result, "return", previous=log[index])
                break
    return log


def run_untraced(
    file_path: str,
    function_name: str,
    x: np.ndarray,
    *,
    module_name: str,
    execution_profile: dict | None = None,
) -> object:
    if Path(file_path).suffix.lower() != ".py":
        raise ValueError("run_untraced currently supports Python targets only")
    source = Path(file_path).read_text(encoding="utf-8")
    code = compile(source, file_path, "exec", dont_inherit=True)
    with target_module(file_path, module_name) as module:
        exec(code, module.__dict__)  # noqa: S102
        install_python_execution_profile(module.__dict__, execution_profile)
        return _call_fn(getattr(module, function_name), _copy_array(x))


class _AssignmentInstrumenter(ast.NodeTransformer):
    def __init__(self, function_name: str, prefix: str, *, trace_returns: bool) -> None:
        self.prefix = prefix
        self._function_name = function_name
        self._trace_returns = trace_returns
        self._active = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        if node.name != self._function_name:
            return node
        prev = self._active
        self._active = True
        node.body = _flatten([self.visit(stmt) for stmt in node.body])
        self._active = prev
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST | list[ast.AST]:
        node = self.generic_visit(node)
        if not self._active:
            return node
        traces = _trace_calls_after_binding(self.prefix, node.lineno, node.targets)
        return [node, *traces] if traces else node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST | list[ast.AST]:
        node = self.generic_visit(node)
        if not self._active:
            return node
        traces = _trace_calls_after_binding(self.prefix, node.lineno, [node.target])
        return [node, *traces] if traces else node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST | list[ast.AST]:
        node = self.generic_visit(node)
        if not self._active or node.value is None:
            return node
        traces = _trace_calls_after_binding(self.prefix, node.lineno, [node.target])
        return [node, *traces] if traces else node

    def visit_Return(self, node: ast.Return) -> ast.AST | list[ast.AST]:
        node = self.generic_visit(node)
        if not self._active or not self._trace_returns or node.value is None:
            return node
        node.value = _make_trace_call_expr(self.prefix, node.lineno, node.value, kind="return")
        return node


def _flatten(stmts: list[ast.AST | list[ast.AST]]) -> list[ast.AST]:
    out: list[ast.AST] = []
    for item in stmts:
        if isinstance(item, list):
            out.extend(item)
        else:
            out.append(item)
    return out


def _trace_calls_after_binding(prefix: str, lineno: int, targets: list[ast.expr]) -> list[ast.stmt]:
    calls: list[ast.stmt] = []
    for target in targets:
        if isinstance(target, ast.Name):
            # Return the observed or injected value directly. Compiler-generated
            # local names would be visible to locals(), vars() and finally blocks.
            observed = _make_trace_call_expr(prefix, lineno, ast.Name(id=target.id, ctx=ast.Load()))
            calls.append(ast.copy_location(ast.Assign(
                targets=[ast.Name(id=target.id, ctx=ast.Store())], value=observed,
            ), target))
    return calls


def _make_trace_call_expr(
    prefix: str,
    lineno: int,
    value_expr: ast.expr,
    *,
    kind: str = "assignment",
) -> ast.Call:
    return ast.Call(
        func=ast.Name(id=prefix + "trace", ctx=ast.Load()),
        args=[
            ast.Constant(value=lineno),
            value_expr,
            ast.Constant(value=kind),
        ],
        keywords=[],
    )
