from __future__ import annotations

import json

import pytest

from numerical_diff import __version__, cli, execution
from numerical_diff.trace_compare import TraceCompareResult


def _result(*, equivalent: bool = True) -> TraceCompareResult:
    return TraceCompareResult(
        equivalent=equivalent,
        trace_equivalent=True,
        samples_checked=2,
        max_abs_error=0.0,
        max_rel_error=0.0,
        counterexample_sample=None if equivalent else 0,
        trace_divergence_sample=None,
        trace_steps_left=1,
        trace_steps_right=1,
    )


def test_cli_outputs_json_and_preserves_sampling_options(monkeypatch, capsys) -> None:
    captured = {}

    def fake_compare(request, *, timeout_seconds):
        captured["request"] = request
        captured["timeout"] = timeout_seconds
        return _result()

    monkeypatch.setattr(execution, "compare_in_subprocess", fake_compare)
    status = cli.main([
        "left.py", "right.py", "--function", "kernel", "--num-samples", "2",
        "--input-shape", "3x4", "--seed", "7", "--method", "lcs",
    ])

    output = json.loads(capsys.readouterr().out)
    request = captured["request"]
    assert status == 0
    assert output["schema_version"] == "0.1"
    assert output["equivalent"] is True
    assert output["compare"]["seed"] == 7
    assert request.input_shape == [3, 4]
    assert request.input_values is None
    assert request.seed == 7
    assert captured["timeout"] == 120


@pytest.mark.parametrize("flag", ["--quiet", "--format=quiet"])
def test_cli_quiet_mode_uses_exit_status(monkeypatch, capsys, flag: str) -> None:
    def quiet_compare(request, *, timeout_seconds):
        assert not request.collect_details
        return _result(equivalent=False)

    monkeypatch.setattr(execution, "compare_in_subprocess", quiet_compare)

    status = cli.main(["left.py", "right.py", "-f", "kernel", flag])

    captured = capsys.readouterr()
    assert status == 1
    assert captured.out == ""
    assert captured.err == ""


def test_cli_runtime_error_returns_three(monkeypatch, capsys) -> None:
    def fail(_request, *, timeout_seconds):
        raise RuntimeError("compiler unavailable")

    monkeypatch.setattr(execution, "compare_in_subprocess", fail)
    status = cli.main(["left.py", "right.py", "-f", "kernel"])

    assert status == 3
    assert "compiler unavailable" in capsys.readouterr().err


@pytest.mark.parametrize("shape, expected", [
    ("8,8", [8, 8]),
    ("8x8", [8, 8]),
    ("[8 8]", [8, 8]),
    ("scalar", []),
])
def test_input_shape_syntax(shape: str, expected: list[int]) -> None:
    assert cli._input_shape(shape) == expected


def test_cli_rejects_invalid_usage() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["left.py", "right.py", "-f", "kernel", "--num-samples", "0"])
    assert exc_info.value.code == 2


def test_cli_rejects_nonpositive_timeout() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["left.py", "right.py", "-f", "kernel", "--timeout", "0"])
    assert exc_info.value.code == 2


def test_cli_version(capsys) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"numerical-diff {__version__}"


def test_doctor_reports_optional_backends_without_failing(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "_package_version", lambda name: "1.0" if name == "numpy" else None)
    monkeypatch.setattr(cli, "_executable_version", lambda *names: (None, None))

    status = cli.main(["doctor", "--json"])

    output = json.loads(capsys.readouterr().out)
    assert status == 0
    assert output["healthy"] is True
    assert next(item for item in output["checks"] if item["component"] == "PyTorch")["required"] is False


def test_doctor_fails_when_requested_backend_is_missing(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "_package_version", lambda name: "1.0" if name == "numpy" else None)
    monkeypatch.setattr(cli, "_executable_version", lambda *names: (None, None))

    status = cli.main(["doctor", "--backend", "fortran", "--json"])

    output = json.loads(capsys.readouterr().out)
    assert status == 1
    assert output["healthy"] is False
    assert {item["component"] for item in output["checks"] if item["required"] and not item["available"]} == {
        "fparser", "GFortran",
    }

@pytest.mark.parametrize("flag,value", [
    ("--seed", "-1"), ("--rtol", "nan"), ("--atol", "inf"),
    ("--timeout", "nan"), ("--timeout", "inf"), ("--input-shape", "8,,8"),
    ("--input-shape", "[8,8"), ("--input-shape", ""), ("--function", " "),
])
def test_invalid_parameters_are_usage_errors(flag, value, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["a.py", "b.py", "-f", "kernel", flag, value])
    assert error.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_seeded_samples_are_lazy_and_reproducible(tmp_path, monkeypatch):
    from numerical_diff import trace_compare
    from numerical_diff.compare import CompareRequest, sample_input

    left, right = tmp_path / "left.py", tmp_path / "right.py"
    left.write_text("def kernel(x): return x")
    right.write_text("def kernel(x): return x + 1")
    seeds = []

    def generate(shape, seed):
        seeds.append(seed)
        return sample_input(shape, seed)

    monkeypatch.setattr(trace_compare, "sample_input", generate)
    request = CompareRequest(str(left), str(right), "kernel", 1000000, [3], 0, 0, seed=7)
    result = trace_compare.compare_trace(request)
    assert result.samples_checked == 1
    assert seeds == [7]
    request.right_path = str(left)
    request.num_samples = 2
    trace_compare.compare_trace(request)
    assert seeds == [7, 7, 8]


def test_doctor_rejects_broken_import_and_executable(tmp_path, monkeypatch, capsys):
    (tmp_path / "torch.py").write_text("raise ImportError('broken native dependency')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(cli, "_package_version", lambda name: "1" if name in ("numpy", "torch") else None)
    monkeypatch.setattr("shutil.which", lambda name: str(tmp_path / "missing") if name == "clang" else None)
    assert cli.main(["doctor", "--backend", "torch", "--backend", "c", "--json"]) == 1
    checks = {c["component"]: c for c in json.loads(capsys.readouterr().out)["checks"]}
    assert not checks["PyTorch"]["available"]
    assert "broken native dependency" in checks["PyTorch"]["detail"]
    assert not checks["Clang"]["available"]


@pytest.mark.parametrize("left,right,status", [
    ("np.ma.masked", "0", 3),
    ("[np.array(2**53+1),0.]", "[np.array(2**53),0.]", 1),
])
def test_cli_preserves_numerical_distinctions(tmp_path, capsys, left, right, status):
    paths = [tmp_path / name for name in ("left.py", "right.py")]
    for path, expr in zip(paths, (left, right)):
        path.write_text(f"import numpy as np\ndef kernel(x): return {expr}\n")
    assert cli.main([*map(str, paths), "-f", "kernel", "-n", "1",
                     "--rtol", "0", "--atol", "0"]) == status
    captured = capsys.readouterr()
    if status == 3:
        assert "MaskedArray" in captured.err
    else:
        assert json.loads(captured.out)["output_max_abs_error"] == 1


def test_shared_defaults_match_service_and_extension(monkeypatch):
    from io import StringIO
    from pathlib import Path
    from numerical_diff import defaults, server
    from numerical_diff.compare import CompareRequest

    payload = dict(left_path="a.py", right_path="b.py", function_name="kernel")
    request = CompareRequest(**payload)
    captured = []

    def record(req, *, timeout_seconds, **kwargs):
        captured.append((req, timeout_seconds))
        return _result()

    monkeypatch.setattr(execution, "compare_in_subprocess", record)
    monkeypatch.setattr(server, "compare_in_subprocess", record)
    assert cli.main(["a.py", "b.py", "-f", "kernel"]) == 0
    monkeypatch.setattr("signal.signal", lambda *_: None)
    monkeypatch.setattr("sys.argv", ["server", "--stdio"])
    monkeypatch.setattr("sys.stdin", StringIO(json.dumps(payload)))
    server.main()
    assert len(captured) == 2
    for req, timeout in captured:
        assert (Path(req.left_path).name, Path(req.right_path).name) == ("a.py", "b.py")
        req.left_path, req.right_path = "a.py", "b.py"
        assert req == request and timeout == defaults.TIMEOUT_SECONDS
    path = Path(__file__).resolve().parents[1] / "vscode-extension/package.json"
    manifest = json.loads(path.read_text())
    assert manifest["sampleDefaults"] == {"python": request.num_samples, "external": 1}
    props = manifest["contributes"]["configuration"]["properties"]
    for name, expected in dict(inputShape=request.input_shape, rtol=request.rtol,
                               atol=request.atol, seed=request.seed, method=request.method,
                               timeoutSeconds=defaults.TIMEOUT_SECONDS).items():
        assert props["numericalDiff." + name]["default"] == expected
    assert props["numericalDiff.method"]["enum"] == list(defaults.METHODS)
    assert "default" not in props["numericalDiff.numSamples"]  # Depends on selected files.
