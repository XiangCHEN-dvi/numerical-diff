from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np

from ..values import InvalidIntervention, checked_cast

MAX_EVENTS = 10000


def execute(args, *, cwd: Path, timeout=20, speculative=False):
    try:
        result = subprocess.run(args, cwd=cwd, text=True, encoding="utf-8", errors="replace", capture_output=True,
                                timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Execution timed out after {timeout}s: {args[0]}") from exc
    if result.returncode:
        # Only target runs emit this marker, immediately before injection.
        # Infrastructure failures (including timeouts) remain fatal.
        marker = "ND_INTERVENTION"
        rejected = speculative and marker in result.stderr.split()
        diagnostic = result.stderr.replace(marker, "").strip()[-4000:]
        error = InvalidIntervention if rejected else RuntimeError
        raise error(f"{Path(args[0]).name} exited with code {result.returncode}: "
                    f"{diagnostic}")
    return result.stdout


def write_request(directory, x, interventions):
    x = np.asarray(x)
    if x.dtype.kind not in "fiu" or x.ndim > 2 or x.size == 0:
        raise ValueError("External inputs must be nonempty real scalar/vector/matrix values")
    if len(interventions) > MAX_EVENTS:
        raise ValueError("Too many interventions")
    # Inputs are transferred by logical shape and Fortran order, not raw memory layout.
    lines = [str(x.ndim), " ".join(map(str, x.shape)) or "1",
             " ".join(format(float(v), ".17g") for v in x.ravel(order="F")),
             str(len(interventions))]
    for index, value in interventions.items():
        a = checked_cast(value, np.float64)
        if (not isinstance(index, (int, np.integer)) or index < 0 or
                a.dtype.kind not in "fiu" or a.ndim > 2 or a.size == 0):
            raise InvalidIntervention("Unsupported intervention index or numerical representation")
        lines.extend([str(index), str(a.ndim), " ".join(map(str, a.shape)) or "1",
                      " ".join(format(float(v), ".17g") for v in a.ravel(order="F"))])
    (directory / "request.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / "trace.txt").unlink(missing_ok=True)


def read_trace(directory, interventions=None):
    from ..models import TraceStep
    trace = []
    path = directory / "trace.txt"
    if not path.exists():
        raise RuntimeError("Backend produced no numerical trace")
    for record in path.read_text(encoding="utf-8").splitlines():
        parts = record.split()
        if len(parts) < 5:
            raise RuntimeError(f"Malformed trace record: {record[:100]}")
        line, kind, dtype, rank = int(parts[0]), int(parts[1]), parts[2], int(parts[3])
        shape = tuple(int(v) for v in parts[4:4 + rank])
        values = np.array([float(v.replace("D", "E")) for v in parts[4 + rank:]], dtype=dtype)
        if kind not in {0, 1} or rank not in {0, 1, 2} or values.size != np.prod(shape):
            raise RuntimeError("Invalid trace event shape or kind")
        injected = None
        if kind == 0 and interventions and len(trace) in interventions:
            # External runners receive float64 over the wire, then cast at
            # the targeted assignment. Mirror that conversion for provenance.
            wire = checked_cast(interventions[len(trace)], np.float64)
            injected = checked_cast(wire, values.dtype)
        trace.append(TraceStep(line, values.reshape(shape, order="F"),
                               "return" if kind else "assignment", injected))
        if len(trace) > MAX_EVENTS:
            raise RuntimeError("Trace event limit exceeded")
    if not trace or trace[-1].kind != "return":
        raise RuntimeError("Backend did not reach a traced return")
    for index in interventions or {}:
        if index >= len(trace) or trace[index].kind != "assignment":
            raise InvalidIntervention(f"Intervention index {index} was not an executed assignment")
    return trace


def edits(source: bytes, replacements):
    last = len(source) + 1
    for start, end, replacement in sorted(replacements, key=lambda e: (e[0], e[1]), reverse=True):
        if end > last:
            raise ValueError("Unsupported overlapping instrumentation sites")
        source = source[:start] + replacement.encode() + source[end:]
        last = start
    return source.decode()
