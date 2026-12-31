"""Check scalar execution, snapshots and live interventions through the production backends."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PYTHON_SOURCE = """def kernel(x):
    a = x + {offset}.0
    b = a * 2.0
    c = b - 4.0
    return c
"""
NATIVE_SOURCE = """double kernel(double x) {{
    double a, b, c;
    a = x + {offset}.0;
    b = a * 2.0;
    c = b - 4.0;
    return c;
}}
"""


def verify(left: list[dict], right: list[dict], intervened: list[dict]) -> None:
    expected = ([2.0, 4.0, 0.0, 0.0], [3.0, 6.0, 2.0, 2.0],
                [3.0, 4.0, 0.0, 0.0])
    for trace, values in zip((left, right, intervened), expected):
        if [e["value"] for e in trace] != values:
            raise AssertionError(f"Unexpected trace: {trace}; expected {values}")
        if [e["kind"] for e in trace] != ["assignment"] * 3 + ["return"]:
            raise AssertionError("Unexpected event kinds")


def probe(directory: Path, extension: str) -> dict:
    import numpy as np
    from numerical_diff.backends import backend_session
    from numerical_diff.instrument import run_traced
    template = {
        "py": PYTHON_SOURCE,
        "c": NATIVE_SOURCE,
        "cpp": NATIVE_SOURCE,
        "f90": ("function kernel(x) result(c)\n real(8),intent(in)::x\n real(8)::a,b,c\n"
                " a=x+{offset}.0d0\n b=a*2.0d0\n c=b-4.0d0\nend function\n"),
        "m": "function c=kernel(x)\n a=x+{offset}.0;\n b=a.*2.0;\n c=b-4.0;\nend\n",
    }[extension]
    traces = []
    with backend_session():
        for phase, offset, intervention in (("left", 1, {}), ("right", 2, {}),
                                            ("intervened", 2, {0: np.asarray(2.0)})):
            path = directory / f"{phase}.{extension}"
            path.write_text(template.format(offset=offset), encoding="utf-8")
            trace = run_traced(str(path), "kernel", np.asarray(1.0), module_name=phase,
                               interventions=intervention)
            traces.append([{"kind": e.kind, "line": e.line, "index": i, "value": float(e.value)}
                           for i, e in enumerate(trace)])
    verify(*traces)
    return {"status": "passed", "assignment_lines": [e["line"] for e in traces[0][:-1]],
            "left": traces[0], "right": traces[1], "intervened": traces[2]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    from numerical_diff.backends import TOOL_NAMES, find_tool
    for language, extension in (("python", "py"), ("c", "c"), ("cpp", "cpp"),
                                ("fortran", "f90"), ("octave", "m")):
        if language in TOOL_NAMES and not find_tool(language):
            names = " or ".join(TOOL_NAMES[language])
            results[language] = {"status": "paused", "reason": f"{names} not found on PATH"}
            continue
        try:
            with tempfile.TemporaryDirectory(prefix="nd-backend-probe-") as tmp:
                results[language] = probe(Path(tmp), extension)
        except Exception as exc:
            results[language] = {"status": "failed", "reason": str(exc)}

    passed = [r for r in results.values() if r["status"] == "passed"]
    cross_language_agreement = all(
        [e["value"] for e in r[phase]] == [e["value"] for e in passed[0][phase]]
        for r in passed[1:] for phase in ("left", "right", "intervened")
    ) if len(passed) > 1 else None

    report = {"scope": "Scalar execution through the shared trace engine",
              "platform": sys.platform, "python": sys.executable,
              "cross_language_trace_agreement": cross_language_agreement,
              "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for language, result in results.items():
        print(f"{language}: {result['status']} {result.get('reason', '')}")
    return int(cross_language_agreement is False or
               any(r["status"] == "failed" for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
