from __future__ import annotations

from pathlib import Path

import numpy as np

from numerical_diff.compare import CompareRequest
from numerical_diff.instrument import TraceStep, run_traced
from numerical_diff.sequence_diff import (
    AlignTag,
    alignment_equivalent,
    max_alignment_error,
    tolerant_lcs_align,
    values_close,
)
from numerical_diff.trace_compare import compare_trace


def test_run_traced_records_simple_assignments_and_return(write_module, tmp_path: Path) -> None:
    module_path = write_module(
        tmp_path / "impl.py",
        """
def kernel(x):
    y = x * 2.0
    z = y + 1.0
    return z
""",
    )

    trace = run_traced(
        module_path,
        "kernel",
        np.ones((2, 2)),
        module_name="traced_impl",
    )

    assert [step.line for step in trace] == [3, 4, 5]
    assert [step.kind for step in trace] == ["assignment", "assignment", "return"]
    np.testing.assert_allclose(trace[0].value, np.full((2, 2), 2.0))
    np.testing.assert_allclose(trace[1].value, np.full((2, 2), 3.0))
    np.testing.assert_allclose(trace[2].value, np.full((2, 2), 3.0))


def test_run_traced_can_intervene_on_assignment_value(write_module, tmp_path: Path) -> None:
    module_path = write_module(
        tmp_path / "impl.py",
        """
def kernel(x):
    a = x + 1.0
    b = a * 2.0
    return b
""",
    )

    trace = run_traced(
        module_path,
        "kernel",
        np.ones((2, 2)),
        module_name="intervened_impl",
        interventions={0: np.full((2, 2), 10.0)},
    )

    np.testing.assert_allclose(trace[0].value, np.full((2, 2), 2.0))
    np.testing.assert_allclose(trace[1].value, np.full((2, 2), 20.0))
    np.testing.assert_allclose(trace[2].value, np.full((2, 2), 20.0))


def test_tolerant_lcs_aligns_close_values_and_marks_insertions() -> None:
    left = [
        TraceStep(1, np.array([1.0])),
        TraceStep(2, np.array([2.0])),
    ]
    right = [
        TraceStep(10, np.array([1.0 + 1e-8])),
        TraceStep(11, np.array([99.0])),
        TraceStep(12, np.array([2.0])),
    ]

    ops = tolerant_lcs_align(left, right, rtol=1e-5, atol=1e-7)

    assert [op.tag for op in ops] == [
        AlignTag.MATCH,
        AlignTag.RIGHT,
        AlignTag.MATCH,
    ]
    assert alignment_equivalent(ops) is False


def test_tolerant_lcs_resynchronizes_after_local_divergence() -> None:
    left = [
        TraceStep(1, np.array([1.0])),
        TraceStep(2, np.array([2.0])),
        TraceStep(3, np.array([3.0])),
        TraceStep(4, np.array([3.0]), kind="return"),
    ]
    right = [
        TraceStep(10, np.array([9.0])),
        TraceStep(11, np.array([2.0])),
        TraceStep(12, np.array([3.0])),
        TraceStep(13, np.array([3.0]), kind="return"),
    ]

    ops = tolerant_lcs_align(left, right, rtol=1e-5, atol=1e-7)

    assert set(op.tag for op in ops[:2]) == {AlignTag.LEFT, AlignTag.RIGHT}
    assert [op.tag for op in ops[2:]] == [AlignTag.MATCH, AlignTag.MATCH, AlignTag.MATCH]
    assert len([op for op in ops if op.tag == AlignTag.MATCH]) == 3


def test_max_alignment_error_includes_divergent_blocks() -> None:
    ops = tolerant_lcs_align(
        [
            TraceStep(1, np.array([1.0])),
            TraceStep(2, np.array([3.0])),
        ],
        [
            TraceStep(10, np.array([1.0])),
            TraceStep(11, np.array([5.0])),
        ],
        rtol=1e-5,
        atol=1e-7,
    )

    max_abs, max_rel = max_alignment_error(ops)

    assert max_abs == 2.0
    assert max_rel == 0.4


def test_values_close_handles_incompatible_shapes() -> None:
    assert values_close(np.ones((2, 2)), np.ones((3,)), rtol=1e-5, atol=1e-7) is False


def test_values_close_rejects_broadcastable_shapes() -> None:
    assert values_close(np.array(1.0), np.ones((4,)), rtol=1e-5, atol=1e-7) is False


def test_values_close_rejects_nan_pairs() -> None:
    assert values_close(np.array([np.nan]), np.array([np.nan]), rtol=1e-5, atol=1e-7) is False


def test_compare_trace_reports_assignment_divergence(write_module, tmp_path: Path) -> None:
    left = write_module(
        tmp_path / "left.py",
        """
def kernel(x):
    y = x * 2.0
    z = y + 1.0
    return z
""",
    )
    right = write_module(
        tmp_path / "right.py",
        """
def kernel(x):
    y = x * 2.0
    z = y + 2.0
    return z
""",
    )

    result = compare_trace(
        CompareRequest(
            left_path=left,
            right_path=right,
            function_name="kernel",
            num_samples=3,
            input_shape=[2, 2],
            rtol=1e-5,
            atol=1e-7,
        )
    )

    assert result.equivalent is False
    assert result.trace_equivalent is False
    assert result.samples_checked == 1
    assert result.counterexample_sample == 0
    assert result.trace_divergence_sample == 0
    assert result.trace_steps_left == 3
    assert result.trace_steps_right == 3
    assert np.isclose(result.max_abs_error, 1.0)


def test_compare_trace_keeps_final_equivalence_when_intermediate_trace_diverges(write_module, tmp_path: Path) -> None:
    left = write_module(
        tmp_path / "left.py",
        """
def kernel(x):
    y = x + 1.0
    z = y - 1.0
    return z
""",
    )
    right = write_module(
        tmp_path / "right.py",
        """
def kernel(x):
    y = x + 2.0
    z = y - 2.0
    return z
""",
    )

    result = compare_trace(
        CompareRequest(
            left_path=left,
            right_path=right,
            function_name="kernel",
            num_samples=3,
            input_shape=[2, 2],
            rtol=1e-5,
            atol=1e-7,
        )
    )

    assert result.equivalent is True
    assert result.trace_equivalent is False
    assert result.samples_checked == 3
    assert result.counterexample_sample is None
    assert result.trace_divergence_sample == 0


def test_compare_trace_resynchronizes_after_local_divergence(write_module, tmp_path: Path) -> None:
    left = write_module(
        tmp_path / "left.py",
        """
def kernel(x):
    a = x + 1.0
    b = x * 2.0
    c = b + 3.0
    return c
""",
    )
    right = write_module(
        tmp_path / "right.py",
        """
def kernel(x):
    a = x + 9.0
    b = x * 2.0
    c = b + 3.0
    return c
""",
    )

    result = compare_trace(
        CompareRequest(
            left_path=left,
            right_path=right,
            function_name="kernel",
            num_samples=1,
            input_shape=[2, 2],
            rtol=1e-5,
            atol=1e-7,
        )
    )

    assert result.equivalent is True
    assert result.trace_equivalent is False
    assert result.trace_divergence_sample == 0


def test_compare_trace_tracks_propagated_numerical_difference(write_module, tmp_path: Path) -> None:
    left = write_module(
        tmp_path / "left.py",
        """
def kernel(x):
    a = x + 1.0
    b = a * 2.0
    c = b - 4.0
    return c
""",
    )
    right = write_module(
        tmp_path / "right.py",
        """
def kernel(x):
    a = x + 2.0
    b = a * 2.0
    c = b - 4.0
    return c
""",
    )

    result = compare_trace(
        CompareRequest(
            left_path=left,
            right_path=right,
            function_name="kernel",
            num_samples=1,
            input_shape=[2, 2],
            rtol=1e-5,
            atol=1e-7,
        )
    )

    assert result.equivalent is False
    assert result.trace_equivalent is False
    assert result.counterexample_sample == 0
    assert result.trace_divergence_sample == 0


def test_compare_trace_brute_force_intervention_localizes_propagated_difference(write_module, tmp_path: Path) -> None:
    left = write_module(
        tmp_path / "left.py",
        """
def kernel(x):
    a = x + 1.0
    b = a * 2.0
    c = b - 4.0
    return c
""",
    )
    right = write_module(
        tmp_path / "right.py",
        """
def kernel(x):
    a = x + 2.0
    b = a * 2.0
    c = b - 4.0
    return c
""",
    )

    result = compare_trace(
        CompareRequest(
            left_path=left,
            right_path=right,
            function_name="kernel",
            num_samples=1,
            input_shape=[2, 2],
            rtol=1e-5,
            atol=1e-7,
            method="brute_force_intervention",
        )
    )

    assert result.equivalent is False
    assert result.trace_equivalent is False
    assert result.counterexample_sample == 0
    assert result.trace_divergence_sample == 0
    assert np.isclose(result.max_abs_error, 1.0)
    sample = result.samples[0]
    assert sample["intervention"]["target_line"] == 3
    assert sample["intervention"]["donor_line"] == 3
    matches = [op for op in sample["alignment"] if op["tag"] == "match"]
    assert [op["left"]["line"] for op in matches] == [4, 5, 6]
    assert [op["right"]["line"] for op in matches] == [4, 5, 6]
    assert {op["tag"] for op in sample["alignment"][:2]} == {"left", "right"}


def test_trace_snapshots_survive_mutation_and_preserve_input(write_module, tmp_path: Path) -> None:
    module = write_module(tmp_path / "mutation.py", "def kernel(x):\n    a = x\n    a += 1\n    return a\n")
    x = np.zeros(2)
    trace = run_traced(module, "kernel", x, module_name="mutation")
    np.testing.assert_array_equal(trace[0].value, [0, 0])
    np.testing.assert_array_equal(trace[1].value, [1, 1])
    np.testing.assert_array_equal(x, [0, 0])


def test_return_events_cannot_match_assignment_values() -> None:
    left = [TraceStep(1, np.array([1.])), TraceStep(2, np.array([2.]), "return")]
    right = [TraceStep(10, np.array([2.])), TraceStep(11, np.array([1.]), "return")]
    ops = tolerant_lcs_align(left, right, 1e-5, 1e-7)
    assert all(op.tag != AlignTag.MATCH for op in ops)


def test_precision_intervention_restores_return_pairing(write_module, tmp_path: Path) -> None:
    left = write_module(tmp_path / "left.py", "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    y = x.astype(np.float64)\n    z = y + 1e-8\n    return z\n")
    right = write_module(tmp_path / "right.py", "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    y = x.astype(np.float32)\n    z = (y + np.float32(1e-8)).astype(np.float64)\n    return z\n")
    result = compare_trace(CompareRequest(
        left, right, "kernel", 1,
        [4, 3], 1e-12, 1e-12, "brute_force_intervention"))
    assert result.equivalent is False
    sample = result.samples[0]
    assert sample["intervention"]["donor_line"] == 6
    returns = [op for op in sample["alignment"]
               if any(op[side] and op[side]["kind"] == "return" for side in ("left", "right"))]
    assert len(returns) == 1
    assert returns[0]["tag"] == "match"
    assert returns[0]["left"]["kind"] == returns[0]["right"]["kind"] == "return"


def test_function_range_includes_signature_and_unexecuted_branch(write_module, tmp_path: Path) -> None:
    source = "import numpy as np\n\ndef kernel(\n    x,\n):\n    # context\n    if False:\n        y = x + 9\n    return x\n\ndef other():\n    return 0\n"
    module = write_module(tmp_path / "impl.py", source)
    result = compare_trace(CompareRequest(module, module, "kernel", 1, [2], 1e-5, 1e-7))
    assert result.function_ranges == {"left": {"start": 3, "end": 9}, "right": {"start": 3, "end": 9}}
