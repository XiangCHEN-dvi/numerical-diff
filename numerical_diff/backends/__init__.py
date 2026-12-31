"""Prepared external trace runners, scoped to a single comparison."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

TOOL_NAMES = {
    "c": ("clang",),
    "cpp": ("clang++",),
    "fortran": ("gfortran",),
    "octave": ("octave-cli", "octave"),
}


def find_tool(language):
    for name in TOOL_NAMES[language]:
        path = shutil.which(name)
        if path:
            return path
    return None


def executable(language):
    path = find_tool(language)
    if path:
        return path
    names = " or ".join(TOOL_NAMES[language])
    raise RuntimeError(f"Missing tool: {names}. Install it, add it to PATH, and run "
                       "`numerical-diff doctor` to verify the environment.")


_session = ContextVar("nd_backend_session", default=None)


@contextmanager
def backend_session():
    if _session.get() is not None:
        yield
        return
    with TemporaryDirectory(prefix="numerical-diff-") as directory:
        token = _session.set((Path(directory), {}))
        try:
            yield
        finally:
            _session.reset(token)


def language_for(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        return "python"
    if suffix == ".c":
        return "c"
    if suffix in {".cpp", ".cc", ".cxx"}:
        return "cpp"
    if suffix in {".f90", ".f95", ".f03", ".f08"}:
        return "fortran"
    if suffix == ".m":
        return "octave"
    raise ValueError(f"Unsupported source extension {suffix!r}: {path}")


def prepared(path: str, name: str):
    state = _session.get()
    if state is None:
        raise RuntimeError("External backends require a backend_session")
    root, cache = state
    key = (str(Path(path).resolve()), name)
    if key not in cache:
        from .native import NativeRunner
        from .fortran import FortranRunner
        from .octave import OctaveRunner
        cls = {"c": NativeRunner, "cpp": NativeRunner,
               "fortran": FortranRunner, "octave": OctaveRunner}[language_for(path)]
        directory = root / str(len(cache))
        directory.mkdir()
        cache[key] = cls(Path(path).resolve(), name, directory)
    return cache[key]


def run_external(path, name, x, *, interventions=None, trace_returns=True):
    if _session.get() is None:
        with backend_session():
            return run_external(path, name, x, interventions=interventions,
                                trace_returns=trace_returns)
    trace = prepared(path, name).run(x, interventions or {})
    return trace if trace_returns else [e for e in trace if e.kind != "return"]


def external_range(path, name):
    if _session.get() is None:
        with backend_session():
            return external_range(path, name)
    return prepared(path, name).function_range
