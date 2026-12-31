"""Run comparisons outside the CLI/service process with a hard time limit."""

from __future__ import annotations

import math
import multiprocessing
import os
import signal
import subprocess
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from multiprocessing.connection import Connection

from .defaults import TIMEOUT_SECONDS as DEFAULT_TIMEOUT_SECONDS
from .models import CompareRequest
from .trace_compare import TraceCompareResult, compare_trace


class ComparisonTimeoutError(TimeoutError):
    """Raised when compared code does not finish before the configured deadline."""


def _comparison_worker(request: CompareRequest, sender: Connection) -> None:
    # Compared programs are allowed to print, but stdout is reserved for the JSON
    # protocol used by the editor service. Redirect file descriptors as well as
    # Python streams so native code cannot corrupt that protocol either.
    if os.name == "posix":
        os.setsid()
    try:
        with open(os.devnull, "w", encoding="utf-8") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with redirect_stdout(sink), redirect_stderr(sink):
                result = compare_trace(request)
                sink.flush()
        sender.send(("ok", result))
    except BaseException as exc:  # The parent must receive failures from user code.
        try:
            sender.send(("error", f"{type(exc).__name__}: {exc}"))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        sender.close()


def validate_timeout(seconds: float) -> None:
    if not math.isfinite(seconds) or seconds <= 0 or seconds > threading.TIMEOUT_MAX:
        raise ValueError("timeout must be finite, positive and within the system timer range")


def kill_worker(process) -> None:
    """Stop a multiprocessing worker or Popen launched in its own session."""
    # The worker creates a private session before executing any user code.
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass  # The deadline can expire before setsid().
    elif os.name == "nt" and process.pid:
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, timeout=3, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        process.kill()
    except ProcessLookupError:
        pass


def compare_in_subprocess(
    request: CompareRequest,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    cancelled: threading.Event | None = None,
) -> TraceCompareResult:
    """Execute one comparison in a disposable process.

    This contains interpreter corruption and allows hung code to be terminated.
    It is deliberately not described as a security sandbox: the child retains the
    current user's filesystem, network, and process permissions.
    """
    validate_timeout(timeout_seconds)
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_comparison_worker, args=(request, sender))
    deadline = time.monotonic() + timeout_seconds

    def remaining():
        return max(0.0, deadline - time.monotonic())

    def wait_interval():
        # Keep cancellation outside the signal handler, including during spawn.
        if cancelled is not None:
            if cancelled.is_set():
                raise RuntimeError("comparison service terminated")
            return min(remaining(), 0.1)
        return min(remaining(), 86400)

    # poll() only guarantees the first bytes are ready. Drain the full message
    # concurrently so a large result cannot block the worker or the deadline.
    replies = []

    def receive():
        with receiver:
            try:
                replies.append(receiver.recv())
            except (EOFError, OSError):
                pass

    try:
        process.start()
    except BaseException:
        receiver.close()
        raise
    finally:
        sender.close()
    reader = threading.Thread(target=receive, daemon=True)
    try:
        reader.start()
        while reader.is_alive() and remaining() > 0:
            reader.join(wait_interval())
        # Some platforms convert process wait durations to 32-bit milliseconds.
        while process.is_alive() and remaining() > 0:
            process.join(wait_interval())
        if reader.is_alive() or process.is_alive() or not remaining():
            raise ComparisonTimeoutError(
                f"comparison timed out after {timeout_seconds:g} seconds"
            )
        if not replies:
            raise RuntimeError(
                f"comparison worker exited without a result (exit code {process.exitcode})"
            )
        status, payload = replies[0]
    finally:
        if process.is_alive() or reader.is_alive():
            kill_worker(process)
            process.join(timeout=1)
        if reader.is_alive():
            reader.join(timeout=1)

    if status == "error":
        raise RuntimeError(payload)
    return payload
