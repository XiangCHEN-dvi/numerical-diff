from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.oracles import reference
from benchmarks.run import (MANIFEST, ROOT, _comparison_indexes, close, output,
                            read_json, run_case, trace, validate_alignment)
from numerical_diff.backends import backend_session, find_tool
from numerical_diff.compare import CompareRequest, _as_numpy
from numerical_diff.instrument import TraceStep, run_traced, run_untraced
from numerical_diff.trace_compare import compare_trace


ENTRIES = read_json(MANIFEST)["cases"]


def test_manifest_coverage_and_single_source_precision():
    assert len({e["id"] for e in ENTRIES}) == 36
    assert Counter(e["group"] for e in ENTRIES) == {
        "execution_stack_variation": 12, "program_representation_variation": 7, "program_logic_variation": 17}
    assert Counter(e["domain"] for e in ENTRIES) == {"ai": 11, "scientific": 13, "general": 12}
    domain_order = {"ai": 0, "scientific": 1, "general": 2}
    for group in read_json(MANIFEST)["groups"]:
        domains = [e["domain"] for e in ENTRIES if e["group"] == group]
        assert domains == sorted(domains, key=domain_order.__getitem__)
    representation_variants = []
    for entry in ENTRIES:
        path = ROOT / entry["path"]
        case = read_json(path / "case.json")
        assert case["id"] == entry["id"]
        assert case["oracle"]["minimum_edit_distance"] is None
        # Identical fixtures across cases are intentional. Each case must
        # remain independently runnable without linking into a sibling.
        for relative in [case["input_file"], *(impl["path"] for impl in case["implementations"])]:
            assert not (path / relative).is_symlink()
            assert (path / relative).resolve().is_relative_to(path.resolve())
        assert len(read_json(path / case["input_file"])) == 3
        for impl in case["implementations"]:
            assert (path / impl["path"]).is_file()
        if entry["group"] == "execution_stack_variation":
            assert {i["path"] for i in case["implementations"]} == {"kernel.py"}
            assert len(case["implementations"]) == 2
            if case["factor"] == "numeric_precision":
                assert {i["dtype"] for i in case["implementations"]} == {"float32", "float64"}
        elif entry["group"] == "program_representation_variation":
            assert {i["language"] for i in case["implementations"]} == {
                "python", "c", "cpp", "fortran", "octave"}
            assert len(case["implementations"]) == 14
            assert not (path / "python.py").exists()
            assert {"numpy", "pytorch", "jax"} <= {i["id"] for i in case["implementations"]}
            canonical = {i["id"]: i for i in case["implementations"]
                         if "implementation_variant" not in i}
            assert canonical["c"]["framework"] == "nd_array"
            assert canonical["cpp"]["framework"] == "eigen"
            variants = [i for i in case["implementations"] if "implementation_variant" in i]
            assert len(variants) == 7
            representation_variants.extend(variants)
        else:
            assert all(i["language"] == "python" and i["dtype"] == "float64"
                       for i in case["implementations"])
    assert Counter(i.get("framework", i["language"]) for i in representation_variants) == {
        "numpy": 7, "pytorch": 7, "jax": 7, "c": 7,
        "cpp": 7, "fortran": 7, "octave": 7}
    assert {i["implementation_variant"] for i in representation_variants} == {"equivalent", "faulty"}


@pytest.mark.parametrize("entry", [e for e in ENTRIES if e["group"] != "program_representation_variation"],
                         ids=lambda e: e["id"])
def test_python_benchmark_contracts(entry):
    result = run_case(entry)
    assert result["status"] == "passed", result.get("error")
    assert len(result["comparisons"]) == 3


def test_missing_compiler_is_not_a_pass(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    entry = next(e for e in ENTRIES if e["group"] == "program_representation_variation")
    result = run_case(entry)
    assert result["status"] == "missing_tool"
    assert result["comparisons"] == []


def test_program_representation_alternatives_form_cross_ecosystem_cycle():
    for entry in (e for e in ENTRIES if e["group"] == "program_representation_variation"):
        case = read_json(ROOT / entry["path"] / "case.json")
        impls = case["implementations"]
        pairs = list(_comparison_indexes(case, impls))
        alternative_pairs = [(impls[left], impls[right]) for left, right in pairs
                             if "implementation_variant" in impls[left]]
        assert len(pairs) == 28
        assert len(alternative_pairs) == 7
        assert all("implementation_variant" in right for _, right in alternative_pairs)
        assert all(left["variant_of"] != right["variant_of"]
                   for left, right in alternative_pairs)
        assert [(left["variant_of"], right["variant_of"])
                for left, right in alternative_pairs] == [
                    ("numpy", "pytorch"), ("pytorch", "jax"), ("jax", "c"),
                    ("c", "cpp"), ("cpp", "fortran"), ("fortran", "octave"),
                    ("octave", "numpy")]


@pytest.mark.parametrize("entry", [e for e in ENTRIES if e["group"] == "program_representation_variation"],
                         ids=lambda e: e["id"])
@pytest.mark.parametrize("framework", ["numpy", "pytorch", "jax"])
def test_program_representation_implementations(entry, framework):
    library = pytest.importorskip("torch" if framework == "pytorch" else framework)
    path = ROOT / entry["path"]
    case = read_json(path / "case.json")
    impl = next(i for i in case["implementations"] if i["id"] == framework)
    numpy_impl = next(i for i in case["implementations"] if i["id"] == "numpy")
    for sample in read_json(path / case["input_file"]):
        values = sample["values"]
        result = run_untraced(str(path / impl["path"]), "kernel", np.asarray(values, dtype=np.float64),
                              module_name="framework_test")
        if framework == "pytorch":
            assert isinstance(result, library.Tensor) and result.device.type == "cpu"
        elif framework == "jax":
            assert isinstance(result, library.Array)
            assert all(d.platform == "cpu" for d in result.devices())
        else:
            assert isinstance(result, np.ndarray)
        events = trace(path, impl, values)
        expected_events = trace(path, numpy_impl, values)
        assert len(events) == len(expected_events)
        assert all(np.asarray(e.value).dtype == np.dtype("float64") for e in events)
        assert np.array_equal(_as_numpy(result), output(events))
        assert close(output(events), reference(case["task"], values), case["oracle"])
        for left, right in zip(events, expected_events):
            assert left.kind == right.kind and close(left.value, right.value, case["numerical_policy"])
        replacement = {0: np.zeros_like(events[0].value)}
        changed = trace(path, impl, values, replacement)
        expected_changed = trace(path, numpy_impl, values, replacement)
        assert len(changed) == len(expected_changed)
        assert all(close(a.value, b.value, case["numerical_policy"])
                   for a, b in zip(changed, expected_changed))


@pytest.mark.parametrize("implementation_id", ["c", "cpp"])
def test_native_canonical_stages_align_with_numpy(implementation_id):
    if not find_tool(implementation_id):
        pytest.skip(f"Missing runtime: {implementation_id}")
    if implementation_id == "cpp":
        from numerical_diff.backends.native import _eigen_include
        try:
            _eigen_include()
        except RuntimeError as exc:
            pytest.skip(str(exc))

    entries = [e for e in ENTRIES if e["group"] == "program_representation_variation"]
    with backend_session():
        for entry in entries:
            path = ROOT / entry["path"]
            case = read_json(path / "case.json")
            implementations = {i["id"]: i for i in case["implementations"]
                               if "implementation_variant" not in i}
            native_impl = implementations[implementation_id]
            numpy_impl = implementations["numpy"]
            samples = read_json(path / case["input_file"])
            for sample_index, sample in enumerate(samples):
                native_events = trace(path, native_impl, sample["values"])
                numpy_events = trace(path, numpy_impl, sample["values"])
                assert len(native_events) == len(numpy_events)
                assert [e.kind for e in native_events] == [e.kind for e in numpy_events]
                assert all(close(a.value, b.value, case["numerical_policy"])
                           for a, b in zip(native_events, numpy_events))
                if sample_index == 0:
                    donor = np.zeros_like(numpy_events[0].value)
                    native_changed = trace(path, native_impl, sample["values"], {0: donor})
                    numpy_changed = trace(path, numpy_impl, sample["values"], {0: donor})
                    assert len(native_changed) == len(numpy_changed)
                    assert all(close(a.value, b.value, case["numerical_policy"])
                               for a, b in zip(native_changed, numpy_changed))


def test_missing_framework_is_not_a_pass(monkeypatch):
    def missing(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'jax'")
    monkeypatch.setattr("benchmarks.run.trace", missing)
    monkeypatch.setattr("shutil.which", lambda name: name)
    entry = next(e for e in ENTRIES if e["group"] == "program_representation_variation")
    result = run_case(entry)
    assert result["status"] == "missing_dependency"
    assert "jax" in result["error"]


def test_independent_reference_known_values():
    np.testing.assert_allclose(reference("temperature", [-40, 32, 212]), [-40, 0, 100])
    assert reference("variance", [10000, 10001, 10002, 10003]) == 1.25
    np.testing.assert_allclose(reference("softmax", [0, 0]), [.5, .5])
    np.testing.assert_allclose(reference("stencil", [1, 2, 4], "right"), [0, 1, -6])
    np.testing.assert_allclose(reference("loop_trip_count_neutral", [1, 2]), [8, 10])
    np.testing.assert_allclose(reference("branch_diverge_reconverge", [-2, 1]), [2, 4])
    np.testing.assert_allclose(reference("independent_operation_reordering", [1, 2]), [4, 7])
    np.testing.assert_allclose(reference("triangular_sum", [5]), [15])
    np.testing.assert_allclose(reference("newton_iteration", [-0.811595]), [-1.7692923542386314])
    with pytest.raises(ValueError, match="No independent reference"):
        reference("unknown", [1])


@pytest.mark.parametrize("case_id, expected_lengths", [
    ("loop_iteration_fault", (6, 6)),
    ("loop_trip_count_neutral", (6, 7)),
    ("branch_diverge_reconverge", (5, 5)),
    ("independent_operation_reordering", (4, 4)),
    ("triangular_sum_loop_vs_formula", (8, 3)),
])
def test_dynamic_control_and_reordering_trace_contracts(case_id, expected_lengths):
    entry = next(e for e in ENTRIES if e["id"] == case_id)
    path = ROOT / entry["path"]
    case = read_json(path / "case.json")
    values = read_json(path / case["input_file"])[0]["values"]
    traces = [trace(path, impl, values) for impl in case["implementations"]]
    assert tuple(map(len, traces)) == expected_lengths
    if case_id == "loop_iteration_fault":
        assert traces[0][1].line == traces[0][2].line == traces[0][3].line
        assert close(traces[0][1].value, traces[1][1].value, case["numerical_policy"])
        assert not close(traces[0][2].value, traces[1][2].value, case["numerical_policy"])
    elif case_id == "loop_trip_count_neutral":
        assert close(output(traces[0]), output(traces[1]), case["numerical_policy"])
    elif case_id == "branch_diverge_reconverge":
        assert traces[0][1].line != traces[1][1].line
        assert not close(traces[0][1].value, traces[1][1].value, case["numerical_policy"])
        assert all(close(a.value, b.value, case["numerical_policy"])
                   for a, b in zip(traces[0][2:], traces[1][2:]))
    elif case_id == "independent_operation_reordering":
        assert close(traces[0][0].value, traces[1][1].value, case["numerical_policy"])
        assert close(traces[0][1].value, traces[1][0].value, case["numerical_policy"])
    else:
        assert close(output(traces[0]), output(traces[1]), case["numerical_policy"])
        assert len(traces[0]) > len(traces[1])


def test_replay_rejects_broadcast_matches():
    left = TraceStep(1, np.asarray(1.0), "assignment")
    right = TraceStep(2, np.ones(4), "assignment")
    sample = {"intervention": None, "alignment": [{"tag": "match",
        "left": {"line": 1, "shape": [], "kind": "assignment"},
        "right": {"line": 2, "shape": [4], "kind": "assignment"}}]}
    with pytest.raises(AssertionError, match="Invalid numerical match"):
        validate_alignment(sample, [[left], [right]], ROOT, [], [], {"rtol": 0, "atol": 0})


def test_fixed_inputs_and_precision_replay(tmp_path):
    path = tmp_path / "kernel.py"
    path.write_text("import numpy as np\ndef kernel(x):\n"
                    "    mean = np.mean(x, dtype=x.dtype)\n"
                    "    out = mean * np.asarray(2, dtype=x.dtype)\n"
                    "    return out\n")
    events = run_traced(str(path), "kernel", np.array([1, 2], dtype=np.float32),
                        module_name="precision_test", interventions={0: np.float64(3)})
    assert all(np.asarray(e.value).dtype == np.dtype("float32") for e in events)
    assert events[-1].value == 6
    request = CompareRequest(str(path), str(path), "kernel", 1, [2], 0, 0,
                             left_dtype="float32", right_dtype="float64", input_values=[[1, 2]])
    result = compare_trace(request)
    assert result.equivalent and result.trace_equivalent
    details = result.samples[0]["alignment"]
    assert all(row["left"]["dtype"] == "float32" for row in details)
    assert all(row["right"]["dtype"] == "float64" for row in details)
    for invalid in (replace(request, input_values=[]), replace(request, input_shape=[3]),
                    replace(request, left_dtype="int32")):
        with pytest.raises(ValueError):
            compare_trace(invalid)


def test_execution_profile_changes_environment_not_source(tmp_path):
    path = tmp_path / "kernel.py"
    path.write_text("import numpy as np\ndef kernel(x):\n"
                    "    denominator = 1.0 + np.exp(-x)\n"
                    "    out = 1.0 / denominator\n"
                    "    return out\n")
    values = np.asarray([1.0], dtype=np.float64)
    profile = {"kind": "numpy_exp_relative_error", "relative_error": 0.01}
    baseline = run_untraced(str(path), "kernel", values, module_name="profile_baseline")
    faulty = run_untraced(str(path), "kernel", values, module_name="profile_faulty",
                           execution_profile=profile)
    assert not np.array_equal(baseline, faulty)
    request = CompareRequest(str(path), str(path), "kernel", 1, [1], 0, 0,
                             input_values=[[1.0]], right_execution_profile=profile)
    result = compare_trace(request)
    assert not result.equivalent
    assert result.trace_divergence_sample == 0


@pytest.mark.parametrize("operator, expression", [
    ("divide", "np.divide(x, np.asarray([2.0, 2.0]))"),
    ("exp", "np.exp(x)"),
    ("matmul", "np.matmul(x.reshape(1, 2), x.reshape(2, 1))"),
    ("max", "np.max(x)"),
    ("mean", "np.mean(x)"),
    ("sin", "np.sin(x)"),
    ("sqrt", "np.sqrt(x)"),
    ("sum", "np.sum(x)"),
])
def test_generic_operator_bias_profile(tmp_path, operator, expression):
    path = tmp_path / "kernel.py"
    path.write_text(
        "import numpy as np\n"
        "def kernel(x):\n"
        f"    out = {expression}\n"
        "    return out\n"
    )
    values = np.asarray([1.0, 4.0], dtype=np.float64)
    profile = {
        "kind": "numpy_operator_bias",
        "operator": operator,
        "relative_error": 0.01,
    }
    baseline = run_untraced(str(path), "kernel", values, module_name="bias_baseline")
    faulty = run_untraced(
        str(path),
        "kernel",
        values,
        module_name="bias_faulty",
        execution_profile=profile,
    )
    assert not np.array_equal(baseline, faulty)


def test_jax_polynomial_variant_does_not_depend_on_previous_kernel():
    jax = pytest.importorskip("jax")
    old = jax.config.values["jax_enable_x64"]
    try:
        jax.config.update("jax_enable_x64", False)
        path = ROOT / "program_representation_variation/languages_polynomial/jax_equivalent.py"
        events = run_traced(str(path), "kernel", np.array([1.]), module_name="standalone")
        assert all(step.value.dtype == np.float64 for step in events)
        assert not jax.config.values["jax_enable_x64"]
    finally:
        jax.config.update("jax_enable_x64", old)


@pytest.mark.parametrize("available", ["octave-cli", "octave"])
def test_octave_discovery_matches_backend_and_benchmark(monkeypatch, available):
    from numerical_diff.backends import executable

    def which(name):
        return None if name in ("octave", "octave-cli") and name != available else name

    monkeypatch.setattr("shutil.which", which)
    assert executable("octave") == available
    # Stop at the first trace, after the benchmark's tool preflight.
    def stop(*args, **kwargs):
        raise ModuleNotFoundError("test dependency")

    monkeypatch.setattr("benchmarks.run.trace", stop)
    entry = next(e for e in ENTRIES if e["id"] == "languages_sigmoid")
    assert run_case(entry)["status"] == "missing_dependency"
