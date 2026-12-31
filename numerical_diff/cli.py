from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
import re
import subprocess
import sys
from typing import Sequence

from . import __version__
from .serialization import dumps
from .backends import find_tool, TOOL_NAMES


_DOCTOR_BACKENDS = ("python", "torch", "jax", *TOOL_NAMES)


def _package_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _import_error(distribution: str) -> str | None:
    module = distribution.replace("-", "_")
    try:
        probe = subprocess.run(
            [sys.executable, "-c", "import importlib, sys; importlib.import_module(sys.argv[1])", module],
            capture_output=True, text=True, errors="replace", timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc)
    if probe.returncode:
        lines = probe.stderr.strip().splitlines()
        return lines[-1][:300] if lines else f"import exited with {probe.returncode}"
    return None


def _executable_version(backend: str) -> tuple[str | None, str | None]:
    path = find_tool(backend)
    if path is None:
        return None, None
    try:
        completed = subprocess.run(
            [path, "--version"], capture_output=True, text=True, errors="replace", timeout=5, check=True,
        )
        first_line = (completed.stdout or completed.stderr).splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        first_line = None
    return path, first_line


def _doctor_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="numerical-diff doctor",
        description="Check optional packages, compilers, and language runtimes.",
    )
    parser.add_argument(
        "--backend", action="append", choices=(*_DOCTOR_BACKENDS, "all"),
        help="Require a backend (repeatable). Without this flag, report all as optional.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def _doctor(argv: Sequence[str]) -> int:
    args = _doctor_parser().parse_args(argv)
    requested = set(args.backend or [])
    if "all" in requested:
        requested = set(_DOCTOR_BACKENDS)

    checks: list[dict[str, object]] = []

    def package(component: str, distribution: str, backend: str, *, always_required=False):
        version = _package_version(distribution)
        error = _import_error(distribution) if version else "not installed"
        required = always_required or backend in requested
        checks.append({
            "component": component, "version": version, "available": error is None,
            "required": required, "backend": backend,
            "detail": error or "import OK",
        })

    def program(component: str, backend: str):
        path, version = _executable_version(backend)
        checks.append({
            "component": component, "version": version, "available": bool(version),
            "required": backend in requested, "backend": backend,
            "detail": (path if version else f"{path} --version failed") if path else "not found on PATH",
        })

    checks.append({
        "component": "Python", "version": sys.version.split()[0], "available": True,
        "required": True, "backend": "python", "detail": sys.executable,
    })
    package("NumPy", "numpy", "python", always_required=True)
    package("PyTorch", "torch", "torch")
    package("JAX", "jax", "jax")
    program("Clang", "c")
    program("Clang++", "cpp")
    package("fparser", "fparser", "fortran")
    program("GFortran", "fortran")
    package("tree-sitter", "tree-sitter", "octave")
    package("tree-sitter-matlab", "tree-sitter-matlab", "octave")
    program("GNU Octave", "octave")

    healthy = all(bool(item["available"]) for item in checks if item["required"])
    if args.json:
        print(dumps({"healthy": healthy, "checks": checks}, indent=2))
    else:
        print(f"{'Component':<20} {'Status':<10} {'Version':<38} Details")
        for item in checks:
            if item["available"]:
                status = "OK"
            elif item["required"]:
                status = "FAILED"
            else:
                status = "optional"
            version = str(item["version"] or "-").splitlines()[0]
            print(f"{item['component']:<20} {status:<10} {version:<38} {item['detail']}")
        if not requested:
            print("\nOptional backends are informational. Use --backend NAME to require one.")
    return 0 if healthy else 1


def _input_shape(value: str) -> list[int]:
    normalized = value.strip().lower()
    if normalized in {"scalar", "[]"}:
        return []
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1].strip()
    if not re.fullmatch(r"\d+(?:(?:\s*[,x]\s*|\s+)\d+)*", normalized):
        raise argparse.ArgumentTypeError("expected 8,8, 8x8, '8 8', or scalar")
    dimensions = [int(item) for item in re.split(r"[,x\s]+", normalized)]
    if any(dimension < 1 for dimension in dimensions):
        raise argparse.ArgumentTypeError("input dimensions must be positive integers")
    return dimensions


def _parser() -> argparse.ArgumentParser:
    from . import defaults

    parser = argparse.ArgumentParser(
        prog="numerical-diff",
        description="Compare programs by numerical behavior instead of source text.",
        epilog="Run `numerical-diff doctor` to check optional backends and system tools.",
    )
    parser.add_argument("left_path", help="First source file")
    parser.add_argument("right_path", help="Second source file")
    parser.add_argument("-f", "--function", required=True, dest="function_name",
                        help="Callable name present in both files")
    parser.add_argument("-n", "--num-samples", type=int, default=defaults.NUM_SAMPLES,
                        help="Number of inputs to compare (default: %(default)s)")
    parser.add_argument("--input-shape", type=_input_shape, default=list(defaults.INPUT_SHAPE), metavar="DIMS",
                        help="Input shape, for example 8,8 or scalar (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=defaults.SEED,
                        help="Non-negative base random seed (default: %(default)s)")
    parser.add_argument("--rtol", type=float, default=defaults.RTOL,
                        help="Relative tolerance (default: %(default)s)")
    parser.add_argument("--atol", type=float, default=defaults.ATOL,
                        help="Absolute tolerance (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=defaults.TIMEOUT_SECONDS,
                        help="Maximum comparison time in seconds (default: %(default)s)")
    parser.add_argument(
        "--method",
        choices=defaults.METHODS,
        default=defaults.METHOD,
        help="Trace alignment method (default: %(default)s)",
    )
    parser.add_argument("--format", choices=("json", "quiet"), default="json",
                        dest="output_format", help="Output format (default: json)")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Produce no output; use the exit status only")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    actual_argv = list(argv) if argv is not None else sys.argv[1:]
    if actual_argv and actual_argv[0] == "doctor":
        return _doctor(actual_argv[1:])

    from .compare import CompareRequest
    from .execution import compare_in_subprocess, validate_timeout

    parser = _parser()
    args = parser.parse_args(actual_argv)

    left_path = str(Path(args.left_path).expanduser().resolve())
    right_path = str(Path(args.right_path).expanduser().resolve())
    request = CompareRequest(
        left_path=left_path,
        right_path=right_path,
        function_name=args.function_name,
        num_samples=args.num_samples,
        input_shape=args.input_shape,
        rtol=args.rtol,
        atol=args.atol,
        method=args.method,
        seed=args.seed,
        collect_details=not (args.quiet or args.output_format == "quiet"),
    )

    try:
        request.validate()
        validate_timeout(args.timeout)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        result = compare_in_subprocess(request, timeout_seconds=args.timeout)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"numerical-diff: error: {exc}", file=sys.stderr)
        return 3

    if request.collect_details:
        output = {
            "schema_version": "0.1",
            "left_path": left_path,
            "right_path": right_path,
            "function_name": args.function_name,
            "compare": {
                "num_samples": args.num_samples,
                "input_shape": args.input_shape,
                "rtol": args.rtol,
                "atol": args.atol,
                "seed": args.seed,
                "method": args.method,
                "timeout_seconds": args.timeout,
            },
            **asdict(result),
        }
        print(dumps(output, indent=2))

    return 0 if result.equivalent else 1


if __name__ == "__main__":
    raise SystemExit(main())
