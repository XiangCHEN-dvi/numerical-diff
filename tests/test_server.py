from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_stdio_server_returns_trace_compare_result(write_module, tmp_path: Path) -> None:
    left = write_module(
        tmp_path / "left.py",
        """
def kernel(x):
    return x + 1.0
""",
    )
    right = write_module(
        tmp_path / "right.py",
        """
def kernel(x):
    return 1.0 + x
""",
    )
    request = {
        "left_path": left,
        "right_path": right,
        "function_name": "kernel",
        "num_samples": 2,
        "input_shape": [2, 2],
        "rtol": 1e-5,
        "atol": 1e-7,
    }

    proc = subprocess.run(
        [sys.executable, "-m", "numerical_diff.server", "--stdio"],
        input=json.dumps(request) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    response = json.loads(proc.stdout)

    assert response["status"] == "ok"
    assert response["result"]["equivalent"] is True
    assert response["result"]["trace_equivalent"] is True
    assert response["result"]["samples_checked"] == 2
    assert response["result"]["counterexample_sample"] is None
    assert response["result"]["trace_divergence_sample"] is None
    assert response["result"]["trace_steps_left"] == 1
    assert response["result"]["trace_steps_right"] == 1
    assert len(response["result"]["samples"]) == 2
    assert response["result"]["samples"][0]["alignment"][0]["tag"] == "match"


def test_stdio_server_reports_payload_errors() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "numerical_diff.server", "--stdio"],
        input='{"left_path": "missing.py"}\n',
        text=True,
        capture_output=True,
        check=True,
    )
    response = json.loads(proc.stdout)

    assert response["status"] == "error"
    assert "right_path" in response["message"]


def test_stdio_server_ignores_output_from_compared_code(write_module, tmp_path: Path) -> None:
    path = write_module(
        tmp_path / "noisy.py",
        'print("module output")\ndef kernel(x):\n    print("function output")\n    return x\n',
    )
    request = dict(left_path=path, right_path=path, function_name="kernel",
                   input_shape=[1], num_samples=1, method="lcs")
    proc = subprocess.run([sys.executable, "-m", "numerical_diff.server", "--stdio"],
                          input=json.dumps(request) + "\n", text=True,
                          capture_output=True, check=True)
    response = json.loads(proc.stdout)
    assert response["status"] == "ok"
    assert response["result"]["equivalent"] is True
    assert "module output" not in proc.stdout
    assert "function output" not in proc.stdout


def test_stdio_server_times_out_compared_code(write_module, tmp_path: Path) -> None:
    path = write_module(tmp_path / "loop.py", "def kernel(x):\n    while True:\n        pass\n")
    request = dict(left_path=path, right_path=path, function_name="kernel",
                   input_shape=[1], num_samples=1, method="lcs", timeout_seconds=0.2)
    proc = subprocess.run([sys.executable, "-m", "numerical_diff.server", "--stdio"],
                          input=json.dumps(request) + "\n", text=True,
                          capture_output=True, check=True, timeout=10)
    response = json.loads(proc.stdout)
    assert response["status"] == "error"
    assert "timed out" in response["message"]


def test_stdio_server_accepts_precision_and_fixed_inputs(write_module, tmp_path: Path) -> None:
    path = write_module(tmp_path / "kernel.py", "def kernel(x):\n    return x\n")
    request = dict(left_path=path, right_path=path, function_name="kernel", num_samples=1,
                   input_shape=[1], input_values=[[16777217]], left_dtype="float32",
                   right_dtype="float64", rtol=0, atol=0, method="lcs")
    proc = subprocess.run([sys.executable, "-m", "numerical_diff.server", "--stdio"],
                          input=json.dumps(request) + "\n", text=True, capture_output=True, check=True)
    response = json.loads(proc.stdout)
    assert response["status"] == "ok"
    assert response["result"]["equivalent"] is False
    assert response["result"]["max_abs_error"] == 1


def test_stdio_shape_mismatch_produces_standard_json(write_module, tmp_path: Path) -> None:
    left = write_module(tmp_path / "left.py", "import numpy as np\ndef kernel(x):\n    reduced = np.sum(x, axis=0)\n    return reduced\n")
    right = write_module(tmp_path / "right.py", "import numpy as np\ndef kernel(x):\n    reduced = np.sum(x, axis=1)\n    return reduced\n")
    request = dict(left_path=left, right_path=right,
                   function_name="kernel", input_shape=[4, 3], num_samples=1)
    proc = subprocess.run([sys.executable, "-m", "numerical_diff.server", "--stdio"],
                          input=json.dumps(request) + "\n", text=True,
                          capture_output=True, check=True)
    def reject_constant(value):
        raise AssertionError(f"Invalid JSON constant: {value}")
    response = json.loads(proc.stdout, parse_constant=reject_constant)
    assert response["status"] == "ok"
    assert response["result"]["max_abs_error"] == "inf"
    assert response["result"]["samples"][0]["alignment"]

def test_timeout_includes_worker_shutdown(write_module, tmp_path):
    path = write_module(tmp_path / "thread.py",
                         "import threading, time\ndef kernel(x):\n"
                         "    threading.Thread(target=time.sleep, args=(30,)).start()\n"
                         "    return x\n")
    request = dict(left_path=path, right_path=path, function_name="kernel",
                   num_samples=1, method="lcs", timeout_seconds=2)
    proc = subprocess.run([sys.executable, "-m", "numerical_diff.server", "--stdio"],
                          input=json.dumps(request) + "\n", text=True,
                          capture_output=True, check=True, timeout=10)
    assert "timed out" in json.loads(proc.stdout)["message"]


def test_terminating_service_reaps_active_worker(write_module, tmp_path):
    import os
    import time
    import pytest

    if os.name != "posix":
        pytest.skip("POSIX service shutdown")
    marker = tmp_path / "worker.pid"
    path = write_module(tmp_path / "slow.py", f"""import os, time
from pathlib import Path
def kernel(x):
    Path({str(marker)!r}).write_text(str(os.getpid()))
    time.sleep(15)
    return x
""")
    request = dict(left_path=path, right_path=path, function_name="kernel", num_samples=1)
    proc = subprocess.Popen([sys.executable, "-m", "numerical_diff.server", "--stdio"],
                            stdin=subprocess.PIPE, text=True)
    try:
        proc.stdin.write(json.dumps(request) + "\n")
        proc.stdin.close()
        for _ in range(200):
            if marker.exists() and marker.read_text():
                break
            time.sleep(0.05)
        pid = int(marker.read_text())
        proc.terminate()
        proc.wait(timeout=5)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_service_rejects_changed_source(tmp_path):
    import hashlib
    path = tmp_path / "kernel.py"
    path.write_text("def kernel(x): return x\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    req = dict(left_path=str(path), right_path=str(path), function_name="kernel",
               source_sha256=dict(left=digest, right=digest), num_samples=1)
    def run():
        result = subprocess.run([sys.executable, "-m", "numerical_diff.server", "--stdio"],
                                input=json.dumps(req), text=True, capture_output=True, check=True)
        return json.loads(result.stdout)
    assert run()["status"] == "ok"
    path.write_text("def kernel(x): return x+1\n")
    assert "changed on disk" in run()["message"]
    path.write_text("from pathlib import Path\ndef kernel(x):\n"
                    "    Path(__file__).write_text('def kernel(x): return x')\n    return x\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    req["source_sha256"] = dict(left=digest, right=digest)
    assert "changed on disk" in run()["message"]
