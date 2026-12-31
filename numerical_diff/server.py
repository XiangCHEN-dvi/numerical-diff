from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
import threading
from dataclasses import asdict

from .models import CompareRequest
from . import defaults
from .serialization import dumps
from .execution import DEFAULT_TIMEOUT_SECONDS, compare_in_subprocess


def _check_sources(req, expected):
    if expected is None:
        return
    for side in ("left", "right"):
        path = Path(getattr(req, side + "_path"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[side]:
            raise ValueError(f"{path.name} changed on disk. Run the comparison again.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Numerical compare service")
    parser.add_argument("--stdio", action="store_true", help="Read one JSON request from stdin")
    args = parser.parse_args()

    if not args.stdio:
        raise SystemExit("Only --stdio mode is supported.")

    line = sys.stdin.readline()
    if not line:
        _write({"status": "error", "message": "empty request"})
        return

    try:
        payload = json.loads(line)
        req = CompareRequest(
            left_path=payload["left_path"],
            right_path=payload["right_path"],
            function_name=payload["function_name"],
            num_samples=payload.get("num_samples", defaults.NUM_SAMPLES),
            seed=payload.get("seed", defaults.SEED),
            input_shape=payload.get("input_shape", list(defaults.INPUT_SHAPE)),
            rtol=float(payload.get("rtol", defaults.RTOL)),
            atol=float(payload.get("atol", defaults.ATOL)),
            method=str(payload.get("method", defaults.METHOD)),
            left_dtype=str(payload.get("left_dtype", defaults.INPUT_DTYPE)),
            right_dtype=str(payload.get("right_dtype", defaults.INPUT_DTYPE)),
            input_values=payload.get("input_values"),
            left_execution_profile=payload.get("left_execution_profile"),
            right_execution_profile=payload.get("right_execution_profile"),
        )
        timeout_seconds = float(payload.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))
        expected = payload.get("source_sha256")
        _check_sources(req, expected)
        cancelled = threading.Event()
        if sys.platform != "win32":
            signal.signal(signal.SIGTERM, lambda *_: cancelled.set())
        result = compare_in_subprocess(req, timeout_seconds=timeout_seconds, cancelled=cancelled)
        _check_sources(req, expected)
        _write({"status": "ok", "result": asdict(result)})
    except Exception as exc:  # pylint: disable=broad-except
        _write({"status": "error", "message": str(exc)})


def _write(obj: dict) -> None:
    sys.stdout.write(dumps(obj) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
