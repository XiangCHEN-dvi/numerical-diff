"""Run controlled cases and validate outputs independently of the diff algorithm."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib import metadata
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

from numerical_diff.backends import TOOL_NAMES, backend_session, find_tool
from numerical_diff.compare import CompareRequest, _as_numpy
from numerical_diff.serialization import dumps
from numerical_diff.execution import kill_worker, validate_timeout
from numerical_diff.instrument import TARGET_MODULE, run_traced, run_untraced
from numerical_diff.trace_compare import compare_trace
from .oracles import reference

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def close(a, b, policy):
    """Independent oracle for real benchmark values, using exact rational arithmetic."""
    from fractions import Fraction
    from numbers import Integral

    def exact(x):
        return int(x) if isinstance(x, Integral) else Fraction(*x.as_integer_ratio())

    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    rtol, atol = Fraction(policy["rtol"]), Fraction(policy["atol"])
    for x, y in zip(a.flat, b.flat):
        if any(not isinstance(v, Integral) and not np.isfinite(v) for v in (x, y)):
            if x != y:
                return False
            continue
        left, right = exact(x), exact(y)
        if abs(left - right) > atol + rtol * abs(right):
            return False
    return True


def environment():
    packages = {}
    for name in ("numpy", "torch", "jax", "jaxlib", "fparser", "tree-sitter", "tree-sitter-matlab"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    versions = {}
    for language, names in TOOL_NAMES.items():
        command = names[-1]  # Keep historical report keys, record the selected path.
        path = find_tool(language)
        if path:
            proc = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=20)
            versions[command] = {"path": path, "version": proc.stdout.splitlines()[0] if proc.stdout else proc.stderr.strip()}
        else:
            versions[command] = None
    return {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "machine": platform.machine(), "tools": versions, "packages": packages,
            "thread_environment": {k: os.environ.get(k) for k in
                                   ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def trace(path, impl, values, interventions=None):
    return run_traced(str(path / impl["path"]), "kernel",
                      np.asarray(values, dtype=impl["dtype"]), module_name=TARGET_MODULE,
                      interventions=interventions,
                      execution_profile=impl.get("execution_profile"))


def output(events):
    return next(e.value for e in reversed(events) if e.kind == "return")


def _pair_relation(case, left, right):
    left_class = left.get("expected_output_class")
    right_class = right.get("expected_output_class")
    if left_class is None and right_class is None:
        return case["output_relation"]
    left_class = left_class or "correct"
    right_class = right_class or "correct"
    return "equal" if left_class == right_class else "different"


def _comparison_indexes(case, impls):
    pairing = case.get("pairing")
    if pairing is None:
        return combinations(range(len(impls)), 2)
    if pairing != "canonical_all_plus_cyclic_variants":
        raise ValueError(f"Unknown comparison pairing: {pairing}")
    canonical = [i for i, impl in enumerate(impls) if "implementation_variant" not in impl]
    pairs = list(combinations(canonical, 2))
    variants = {impl["variant_of"]: i for i, impl in enumerate(impls)
                if "implementation_variant" in impl}
    canonical_ids = [impls[i]["id"] for i in canonical]
    if set(variants) != set(canonical_ids):
        raise ValueError("Cyclic variant pairing requires one alternative per canonical ecosystem")
    ordered = [variants[canonical_id] for canonical_id in canonical_ids]
    pairs.extend((ordered[i], ordered[(i + 1) % len(ordered)])
                 for i in range(len(ordered)))
    return pairs


def validate_alignment(sample, traces, path, impls, values, policy):
    """Replay the chosen intervention and check every claimed match without LCS."""
    traces = list(traces)
    intervention = sample["intervention"]
    if intervention:
        side = 0 if intervention["side"] == "left" else 1
        donor = traces[1-side][intervention["donor_index"]].value
        traces[side] = trace(path, impls[side], values, {intervention["target_index"]: donor})
    positions = [0, 0]
    for operation in sample["alignment"]:
        consumed = []
        for i, side in enumerate(("left", "right")):
            detail = operation[side]
            if detail is not None:
                event = traces[i][positions[i]]
                positions[i] += 1
                assert detail["line"] == event.line and detail["kind"] == event.kind
                assert detail["shape"] == list(np.asarray(event.value).shape)
                consumed.append(event)
        if operation["tag"] == "match":
            assert len(consumed) == 2 and consumed[0].kind == consumed[1].kind
            assert close(consumed[0].value, consumed[1].value, policy), (
                f"Invalid numerical match: left line {consumed[0].line}, "
                f"shape {np.asarray(consumed[0].value).shape}; right line {consumed[1].line}, "
                f"shape {np.asarray(consumed[1].value).shape}")
    assert positions == [len(t) for t in traces], "Alignment does not cover both executions"


def run_case(entry, method=None):
    if not __debug__:
        raise RuntimeError("Benchmark validation requires assertions; do not use python -O")
    started = time.perf_counter()
    path = ROOT / entry["path"]
    case = read_json(path / "case.json")
    inputs = read_json(path / case["input_file"])
    impls = case["implementations"]
    result = {"id": case["id"], "group": case["group"], "domain": case["domain"],
              "status": "running", "method": method or case["default_method"],
              "checks": [], "comparisons": [], "minimum_edit_distance": None,
              "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(path.iterdir()) if p.is_file()}}
    languages = {impl["language"] for impl in impls}
    missing = sorted(" or ".join(TOOL_NAMES[lang]) for lang in languages & TOOL_NAMES.keys()
                     if not find_tool(lang))
    if missing:
        result.update(status="missing_tool", error=", ".join(missing))
        return result
    try:
        policy = case["numerical_policy"]
        with backend_session():
            for sample in inputs:
                values = sample["values"]
                traces = [trace(path, impl, values) for impl in impls]
                for impl, events in zip(impls, traces):
                    actual = output(events)
                    expected = reference(case["task"], values, impl["id"])
                    oracle_ok = close(actual, expected, case["oracle"])
                    # Precision loss is measured, not rejected; float64 remains the anchor.
                    required = impl.get("oracle_required", impl["dtype"] == "float64")
                    assert np.asarray(actual).shape == expected.shape
                    assert np.isfinite(actual).all(), "Non-finite result"
                    if required:
                        assert oracle_ok, f"Independent reference failed: {impl['id']} {sample['id']}"
                    if impl["language"] == "python":
                        assert all(np.asarray(e.value).dtype == np.dtype(impl["dtype"])
                                   for e in events), "Intermediate precision drift"
                        plain = run_untraced(
                            str(path / impl["path"]), "kernel",
                            np.asarray(values, dtype=impl["dtype"]),
                            module_name=TARGET_MODULE,
                            execution_profile=impl.get("execution_profile"),
                        )
                        if impl.get("framework") == "pytorch":
                            import torch
                            assert isinstance(plain, torch.Tensor) and plain.device.type == "cpu"
                        elif impl.get("framework") == "jax":
                            import jax
                            assert isinstance(plain, jax.Array)
                            assert all(device.platform == "cpu" for device in plain.devices())
                        assert np.array_equal(_as_numpy(plain), actual), "Instrumentation changed output"
                    result["checks"].append({"input": sample["id"], "implementation": impl["id"],
                        "reference_close": oracle_ok, "reference_required": required,
                        "reference_max_abs_error": float(np.max(np.abs(np.asarray(actual)-expected))),
                        "output": np.asarray(actual).tolist(), "trace_steps": len(events),
                        "trace_dtypes": dict(Counter(str(np.asarray(e.value).dtype) for e in events))})
                if "iteration_behavior" in case:
                    behavior = case["iteration_behavior"]
                    for impl, events in zip(impls, traces):
                        states = [event.value for event in events
                                  if event.kind == "assignment"
                                  and event.line == behavior["state_assignment_line"]]
                        expected = behavior["expected"][impl["id"]]
                        tail = states[-behavior["tail_length"]:]
                        assert len(tail) == behavior["tail_length"], "Iteration trace is too short"
                        if expected["kind"] == "cycle":
                            period = expected["period"]
                            assert all(np.array_equal(tail[index], tail[index - period])
                                       for index in range(period, len(tail))), "Expected cycle not found"
                            assert any(not np.array_equal(tail[index], tail[0])
                                       for index in range(1, period)), "Cycle collapsed to a fixed point"
                        elif expected["kind"] == "converged":
                            assert all(close(tail[0], state, policy) for state in tail[1:]), (
                                "Expected converged iteration tail")
                        else:
                            raise ValueError(f"Unknown iteration behavior: {expected['kind']}")
                if "witness" in case:
                    witness = case["witness"]
                    changed = trace(path, impls[1], values, {
                        r["target"]: traces[0][r["donor"]].value for r in witness["replacements"]})
                    start = witness["matching_suffix_from"]
                    assert len(changed) == len(traces[0])
                    assert all(close(a.value, b.value, policy)
                               for a, b in zip(traces[0][start:], changed[start:])), "Invalid witness"
                if "natural_recovery_from" in case:
                    start = case["natural_recovery_from"]
                    assert len(traces[0]) == len(traces[1])
                    assert all(close(a.value, b.value, policy)
                               for a, b in zip(traces[0][start:], traces[1][start:]))
                for index in range(case.get("equal_prefix_length", 0)):
                    assert close(traces[0][index].value, traces[1][index].value, policy)
                for index in case.get("different_event_indexes", []):
                    assert not close(traces[0][index].value, traces[1][index].value, policy)
                if "expected_event_count_delta" in case:
                    assert len(traces[1]) - len(traces[0]) == case["expected_event_count_delta"]
                for index in case.get("different_source_line_indexes", []):
                    assert traces[0][index].line != traces[1][index].line
                for pair in case.get("cross_event_matches", []):
                    assert close(traces[0][pair["left"]].value,
                                 traces[1][pair["right"]].value, policy)
                for side, indexes in case.get("same_source_line_occurrences", {}).items():
                    selected = traces[0 if side == "left" else 1]
                    assert len({selected[index].line for index in indexes}) == 1
                for li, ri in _comparison_indexes(case, impls):
                    left, right = impls[li], impls[ri]
                    a, b = output(traces[li]), output(traces[ri])
                    equal = close(a, b, policy)
                    relation = _pair_relation(case, left, right)
                    assert relation == "measure" or equal == (relation == "equal"), "Output relation failed"
                    request = CompareRequest(str(path / left["path"]), str(path / right["path"]),
                        "kernel", 1, list(np.asarray(values).shape), policy["rtol"], policy["atol"],
                        method=result["method"], left_dtype=left["dtype"], right_dtype=right["dtype"],
                        input_values=[values],
                        left_execution_profile=left.get("execution_profile"),
                        right_execution_profile=right.get("execution_profile"))
                    before = time.perf_counter()
                    comparison = compare_trace(request)
                    elapsed = time.perf_counter() - before
                    assert comparison.equivalent == equal, "Diff output relation disagrees with oracle policy"
                    record = {"input": sample["id"], "left": left["id"],
                        "right": right["id"], "original_output_close": equal,
                        "original_output_exact": np.array_equal(a, b),
                        "seconds": elapsed, "alignment_replay_validated": False,
                        "diff": asdict(comparison)}
                    result["comparisons"].append(record)
                    validate_alignment(comparison.samples[0], [traces[li], traces[ri]], path,
                                       [left, right], values, policy)
                    record["alignment_replay_validated"] = True
        result["status"] = "passed"
    except ModuleNotFoundError as error:
        result.update(status="missing_dependency", error=str(error))
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    result["seconds"] = time.perf_counter() - started
    return result


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=read_json(MANIFEST)["groups"])
    parser.add_argument("--case", action="append", help="Case ID; repeat to select multiple cases")
    parser.add_argument("--method", choices=["lcs", "brute_force_intervention"])
    parser.add_argument("--timeout", type=float, default=180, help="Seconds per case, including compilation")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "reports/benchmark-results.json")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    manifest = read_json(MANIFEST)
    entries = manifest["cases"]
    if args.worker:
        entry = next(e for e in entries if e["id"] == args.worker)
        save(args.output, run_case(entry, args.method))
        return
    if args.case and set(args.case) - {e["id"] for e in entries}:
        parser.error("Unknown case ID")
    entries = [e for e in entries if (not args.group or e["group"] == args.group)
               and (not args.case or e["id"] in args.case)]
    try:
        validate_timeout(args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    if not entries:
        parser.error("Select at least one case and a positive timeout")
    report = {"schema_version": 1, "release": manifest["release"],
              "created_utc": datetime.now(timezone.utc).isoformat(), "environment": environment(),
              "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
              "method_override": args.method, "case_timeout_seconds": args.timeout, "cases": []}
    report["runner_and_engine_sha256"] = {
        str(p.relative_to(ROOT.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in (ROOT, ROOT.parent / "numerical_diff")
        for p in sorted(directory.rglob("*.py"))}
    for entry in entries:
        with tempfile.TemporaryDirectory(prefix="nd-benchmark-") as directory:
            target = Path(directory) / "result.json"
            command = [sys.executable, "-m", "benchmarks.run", "--worker", entry["id"], "--output", str(target)]
            if args.method:
                command.extend(["--method", args.method])
            proc = subprocess.Popen(command, cwd=ROOT.parent, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, start_new_session=os.name == "posix")
            try:
                stdout, stderr = proc.communicate(timeout=args.timeout)
                result = read_json(target) if proc.returncode == 0 and target.exists() else {
                    **entry, "status": "failed", "error": (stderr or stdout)[-4000:]}
                if stderr:
                    result["worker_stderr_tail"] = stderr[-4000:]
            except subprocess.TimeoutExpired:
                kill_worker(proc)
                try:
                    proc.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    # A detached descendant can still hold inherited pipe handles.
                    proc.wait(timeout=2)
                result = {**entry, "status": "timeout", "error": f"Exceeded {args.timeout} seconds"}
        report["cases"].append(result)
        report["status_counts"] = dict(Counter(c["status"] for c in report["cases"]))
        save(args.output, report)
        print(f"{entry['id']}: {result['status']} {result.get('error', '')}", flush=True)
    lines = ["# Benchmark Results", "", f"Run: {report['created_utc']}", "",
             "Passed means output references, configured relations, witnesses, and alignment replay passed;",
             "it does not mean zero trace distance or globally optimal interventions.", "",
             "| Case | Group | Method | Status | Comparisons |", "|---|---|---|---|---:|"]
    lines += [f"| {c['id']} | {c['group']} | {c.get('method', '-')} | {c['status']} | {len(c.get('comparisons', []))} |"
              for c in report["cases"]]
    failures = [c for c in report["cases"] if c["status"] != "passed"]
    if failures:
        lines += ["", "## Failures", ""]
        lines += [f"- {c['id']}: {c.get('error', c['status'])}" for c in failures]
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["status_counts"]))
    if any(c["status"] != "passed" for c in report["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
