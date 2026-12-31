import numpy as np
import pytest

from numerical_diff.compare import CompareRequest
from numerical_diff.sequence_diff import _array_error, values_close
from numerical_diff.trace_compare import compare_trace


def compare(tmp_path, left, right, rtol=0):
    paths = [tmp_path / "left.py", tmp_path / "right.py"]
    for path, body in zip(paths, [left, right]):
        path.write_text("def kernel(x):\n    " + body, encoding="utf-8")
    return compare_trace(CompareRequest(*map(str, paths), "kernel", 1, [1], rtol, 0,
                                        input_values=[[1]]))


def test_left_replay_keeps_right_reference(tmp_path):
    result = compare(tmp_path, "a = 1\n    return 2*a + 6", "a = 2\n    return 9", 0.1)
    assert not result.equivalent
    assert result.samples[0]["intervention"] is None
    assert all(op["tag"] != "match" for op in result.samples[0]["alignment"])


def test_finally_changes_caller_result(tmp_path):
    result = compare(tmp_path, "return x", "try:\n        return x\n    finally:\n        x[0] += 1")
    assert not result.equivalent and result.max_abs_error == 1


def test_module_initialization_is_not_a_sample(tmp_path):
    result = compare(tmp_path, "return x", "return x\n\nkernel(23)")
    assert result.trace_equivalent and result.trace_steps_right == 1


@pytest.mark.parametrize("left,right,equal,error", [
    (2**53, 2**53 + 1, False, 1),
    (2**53 + 1, float(2**53), False, 1),
    (float(2**53), 2**53 + 1, False, 1),
    (2, 2+1j, False, 1),
    (np.inf, 2, False, np.inf),
    (np.int64(-1), np.uint64(2**64-1), False, 2**64),
    (np.uint8(1), np.uint8(2), False, 1),
    ([1, 1], [1], False, np.inf),
    ([], [], True, 0),
    ([np.nan, 2], [0, 1], False, np.inf),
    ([np.inf, 2], [np.inf, 1], False, 1),
    (np.inf, -np.inf, False, np.inf),
    (np.inf, np.inf, True, 0),
])
def test_numeric_edges(left, right, equal, error):
    a, b = np.asarray(left), np.asarray(right)
    assert values_close(a, b, 0, 0) is equal
    absolute, relative = _array_error(a, b)
    assert absolute == error
    assert not np.isnan(relative)


def test_mixed_precision_tolerance():
    assert not values_close(2**53 + 1, float(2**53), 0, 0.5)


def test_decorator_changes_caller_result(tmp_path):
    left, right = tmp_path / "left.py", tmp_path / "right.py"
    left.write_text("def kernel(x): return x", encoding="utf-8")
    right.write_text("def wrap(fn): return lambda x: fn(x) + 1\n"
                     "@wrap\ndef kernel(x): return x", encoding="utf-8")
    result = compare_trace(CompareRequest(str(left), str(right), "kernel", 1, [1], 0, 0,
                                          input_values=[[1]]))
    assert not result.equivalent and result.max_abs_error == 1


@pytest.mark.parametrize("a,b,rtol,atol,expected", [
    (np.float16(1e-7), np.float16(0), 1e-5, 1e-7, False),
    (np.float32(3e38), np.float32(-3e38), 1.5, 0, False),
    (1e308, -1e308, 1.9, 0, False),
    (1e308, -1e308, 2, 0, True),
    (2**53, 2**53+1, 0, 0, False),
    (2**80, 2**80, 0, 0, True),
    (2**80, 2**80+1, 0, 0, False),
    (2**80, float(2**80), 0, 0, True),
])
def test_engine_and_independent_oracle(a, b, rtol, atol, expected):
    from benchmarks.run import close
    assert values_close(a, b, rtol, atol) is expected
    assert close(a, b, dict(rtol=rtol, atol=atol)) is expected


def test_error_pairing_and_original_outputs(tmp_path):
    result = compare(tmp_path, "a=1; return 2", "return 1")
    assert result.max_abs_error == result.output_max_abs_error == 1
    assert result.max_rel_error == result.output_max_rel_error == 1
    result = compare(tmp_path, "a=1; return a+1", "a=3; return a+1")
    sample = result.samples[0]
    assert sample["intervention"] and sample["original_outputs"]["right"] == "4"
    assert sample["original_outputs"]["max_abs_error"] == 2
    assert result.output_max_rel_error == 0.5


def test_preview_and_worst_index(tmp_path):
    result = compare(tmp_path, "return [1.0000001]*10", "return [1.0000002]*10")
    output = result.samples[0]["original_outputs"]
    assert output["left"] != output["right"]
    assert output["largest_difference"]["index"] == [0]
    assert result.samples[0]["alignment"][0]["left"]["difference"]["index"] == [0]


def test_shapes_and_scalar_types(tmp_path):
    from numerical_diff.instrument import _coerce_like
    assert type(_coerce_like(1, np.asarray(2.0))) is int
    result = compare(tmp_path, "a=1; return a", "b=x; return b")
    assert not result.samples[0]["intervention"]
    assert result.samples[0]["search"]["skipped_shape"] == 2


def test_hygienic_names_and_early_stop(tmp_path):
    result = compare(tmp_path, "__nd_trace_index__=7; return __nd_trace_index__",
                     "_nd_index=7; return _nd_index")
    assert result.equivalent and result.trace_equivalent
    assert result.samples[0]["search"]["attempted"] == 0


def test_rejected_candidate_is_visible(tmp_path):
    result = compare(tmp_path, "a=0; return a", "b=2; return 1/b")
    search = result.samples[0]["search"]
    assert search["attempted"] == 2 and search["failed"] == 1
    assert "ZeroDivisionError" in search["first_failure"]


def test_quiet_skips_previews(tmp_path, monkeypatch):
    from numerical_diff import trace_compare
    path = tmp_path / "kernel.py"
    path.write_text("def kernel(x): return x", encoding="utf-8")
    monkeypatch.setattr(trace_compare, "_preview", lambda _: pytest.fail("preview in quiet mode"))
    result = compare_trace(CompareRequest(str(path), str(path), "kernel", 3, [1], 0, 0,
                                          collect_details=False))
    assert result.equivalent and result.samples_checked == 3 and not result.samples


def test_overflow_keeps_relative_error():
    assert _array_error(np.asarray(1e308), np.asarray(-1e308)) == (np.inf, 2)
    assert _array_error(np.asarray(2**80), np.asarray(2**80 + 1))[0] == 1
    with pytest.raises(TypeError, match="numbers"):
        values_close(np.array([{}]), np.array([{}]), 0, 0)


def test_preserve_mixed_sequence_precision(tmp_path):
    result = compare(tmp_path, "return [[2**53+1, 0.0]]", "return [[2**53, 0.0]]")
    assert not result.equivalent
    assert result.output_max_abs_error == 1
    assert result.samples[0]["original_outputs"]["largest_difference"]["index"] == [0, 0]


@pytest.mark.parametrize("body,error", [
    ("assert b>0; return b", "AssertionError"),
    ("return {2: 2}[b]", "KeyError"),
    ("return b if b else (_ for _ in ()).throw(RuntimeError('bad'))", "RuntimeError"),
])
def test_only_candidate_exceptions_are_recoverable(tmp_path, body, error):
    result = compare(tmp_path, "a=0; return 1", "b=2; " + body)
    search = result.samples[0]["search"]
    assert search["attempted"] == 2 and search["failed"] == 1
    assert error in search["first_failure"]
    with pytest.raises(KeyError):
        compare(tmp_path, "return x", "raise KeyError(1)")


def test_backend_bug_remains_fatal(tmp_path, monkeypatch):
    from numerical_diff import instrument
    run = instrument.run_traced

    def broken(*args, **kwargs):
        if kwargs.get("interventions"):
            raise ValueError("backend failed")
        return run(*args, **kwargs)

    monkeypatch.setattr(instrument, "run_traced", broken)
    with pytest.raises(ValueError, match="backend failed"):
        compare(tmp_path, "a=1; return a", "b=2; return b")


def test_truncation_cannot_create_match(tmp_path):
    result = compare(tmp_path, "a=0.5; return a*0", "b=9; return b")
    sample = result.samples[0]
    assert sample["intervention"] is None and sample["search"]["failed"] == 1


def test_report_observed_float_conversion(tmp_path):
    result = compare(tmp_path, "a=0.12501; return 0.125",
                     "import numpy as np; b=np.float16(5); return b")
    chosen = result.samples[0]["intervention"]
    assert chosen["injected_dtype"] == "float16" and chosen["injected_value"] == "0.125"
    assert chosen["donor_dtype"] == "float64" and chosen["donor_value"] == "0.12501"


def test_neutral_module_name(tmp_path):
    body = "return len(__name__)"
    assert compare(tmp_path, body, body).equivalent


def test_module_name_cannot_improve_replay(tmp_path):
    result = compare(tmp_path, "a = 0\n    return 16", "b = 1\n    return len(__name__)")
    assert result.samples[0]["intervention"] is None


@pytest.mark.parametrize("bad", ["{}", "[1, [1]]", "'bad'"])
@pytest.mark.parametrize("body", ["return b if b else BAD", "c = b if b else BAD\n    return b"])
def test_invalid_replay_data(tmp_path, bad, body):
    result = compare(tmp_path, "a = 0\n    return 1", "b = 1\n    " + body.replace("BAD", bad))
    search = result.samples[0]["search"]
    assert search["failed"] == 1
    assert search["succeeded"] == search["attempted"] - 1 > 0
    assert "InvalidIntervention" in search["first_failure"]


@pytest.mark.parametrize("bad", ["{}", "[1, [1]]", "'bad'"])
def test_invalid_original_data_is_fatal(tmp_path, bad):
    with pytest.raises(ValueError):
        compare(tmp_path, "return 1", "return " + bad)


def test_invalid_decorated_replay_result(tmp_path):
    left, right = tmp_path / "left.py", tmp_path / "right.py"
    left.write_text("def kernel(x): a = 0; return 1")
    right.write_text("def wrap(fn): return lambda x: fn(x) or [1, [2]]\n"
                     "@wrap\ndef kernel(x): b = 1; return b")
    result = compare_trace(CompareRequest(str(left), str(right), "kernel", 1, [1], 0, 0,
                                          input_values=[[1]]))
    assert result.samples[0]["search"]["failed"] == 1


@pytest.mark.parametrize("imag", ["inf", "-inf", "nan"])
def test_exact_complex_nonfinite(tmp_path, imag):
    for pair in [("return 2**60", f"return complex(0, float('{imag}'))"),
                 (f"return complex(0, float('{imag}'))", "return 2**60")]:
        result = compare(tmp_path, *pair, rtol=1e-5)
        assert not result.equivalent and not result.trace_equivalent
        assert result.output_max_abs_error == result.output_max_rel_error == np.inf


def test_exact_complex_extreme_magnitude():
    a, b = np.asarray(2**60), np.asarray(complex(1.7e308, 1.7e308))
    assert not values_close(a, b, 0.99, 0)
    assert values_close(a, b, 1, 0)
    assert _array_error(a, b) == (np.inf, 1)
    assert not values_close(2**60 + 1, complex(2**60, 1), 0, 1)
    assert values_close(2**60 + 1, complex(2**60, 1), 0, 1.5)


def test_trace_failure_cannot_enter_target_handler(tmp_path):
    from numerical_diff.instrument import run_untraced, run_traced
    path = tmp_path / "handler.py"
    marker = tmp_path / "branch"
    path.write_text(f"""def kernel(x):
    try:
        a = [x, 2]
    except BaseException:
        return 0
    open({str(marker)!r}, 'w').close()
    return 1
""")
    args = (str(path), "kernel", np.ones(1))
    assert run_untraced(*args, module_name="test") == 1
    marker.unlink()
    with pytest.raises(ValueError):
        run_traced(*args, module_name="test")
    assert marker.exists()


def test_replay_failure_cannot_enter_target_handler(tmp_path):
    right = "b=1\n    try:\n        return b if b else [1,[2]]\n    except ValueError:\n        return 1"
    result = compare(tmp_path, "a=0; return 1", right)
    assert result.samples[0]["search"]["failed"] == 1


def test_rejected_cast_does_not_enter_target_handler(tmp_path):
    from numerical_diff.instrument import run_traced
    from numerical_diff.intervention import InvalidIntervention
    path = tmp_path / "target.py"
    marker = tmp_path / "caught"
    path.write_text(f"""def kernel(x):
    try:
        a = 1
    except ValueError:
        open({str(marker)!r}, 'w').close()
        return 0
    return a
""")
    with pytest.raises(InvalidIntervention):
        run_traced(str(path), "kernel", np.ones(1), module_name="test",
                   interventions={0: np.asarray(1.5)})
    assert not marker.exists()


def test_mixed_complex_integer_trace(tmp_path):
    body = "a = [2**53 + 1, 1j]; return a"
    assert compare(tmp_path, body, body).trace_equivalent
    result = compare(tmp_path, body, "a = [2**53, 1j]; return a")
    assert not result.equivalent and result.output_max_abs_error == 1
    assert result.samples[0]["search"]["succeeded"] == 2


def test_packed_alignment_matches_full_table(monkeypatch):
    import itertools
    from numerical_diff import sequence_diff as engine
    from numerical_diff.instrument import TraceStep

    monkeypatch.setattr(engine, "values_close", lambda a, b, *_: a == b)
    sequences = [bits for n in range(6) for bits in itertools.product([0, 1], repeat=n)]
    traces = [[TraceStep(i, np.asarray(v)) for i, v in enumerate(bits)] for bits in sequences]
    for left, right in itertools.product(traces, repeat=2):
        dp = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
        for i, a in enumerate(left, 1):
            for j, b in enumerate(right, 1):
                dp[i][j] = (dp[i-1][j-1] + 1 if a.value == b.value
                            else max(dp[i-1][j], dp[i][j-1]))
        expected = []
        i, j = len(left), len(right)
        while i or j:
            if i and j and left[i-1].value == right[j-1].value:
                expected.append("match")
                i -= 1
                j -= 1
            elif j and (not i or dp[i][j-1] >= dp[i-1][j]):
                expected.append("right")
                j -= 1
            else:
                expected.append("left")
                i -= 1
        ops = engine.tolerant_lcs_align(left, right, 0, 0)
        assert [op.tag.value for op in ops] == expected[::-1]


def test_adjacent_complex_overflow(tmp_path):
    a = complex(1.7e308, 1.7e308)
    b = complex(1.7e308, 1.6999999999999997e308)
    assert not compare(tmp_path, f"return {a!r}", f"return {b!r}").equivalent
    for x, y in [(a, b), (b, a)]:
        assert not values_close(x, y, 1e-18, 0)
        assert values_close(x, y, 1e-15, 0)
        assert values_close(x, x, 0, 0)
        absolute, relative = _array_error(np.asarray(x), np.asarray(y))
        assert absolute == abs(a-b)
        assert 8e-17 < relative < 9e-17
