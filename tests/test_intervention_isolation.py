import numpy as np
import pytest

from numerical_diff.compare import CompareRequest
from numerical_diff.instrument import TraceStep, _coerce_like, run_traced
from numerical_diff import trace_compare


def test_independent_snapshots_and_interventions():
    original = np.arange(6.0)[::2]
    donor = TraceStep(1, original).value
    assert not donor.flags.writeable
    assert original.flags.writeable
    original[:] = -1
    for dtype in (np.float64, np.float32):
        live = _coerce_like(np.empty(3, dtype=dtype), donor)
        assert live.dtype == dtype
        assert not np.shares_memory(live, donor)
        live += 5
        np.testing.assert_array_equal(donor, [0, 2, 4])


def test_object_arrays_and_nested_containers():
    source = np.empty(1, dtype=object)
    source[0] = {"items": [np.array([1])]}
    snapshot = TraceStep(1, source).value
    source[0]["items"][0][0] = 3
    for target in (source, [{}], ({},)):
        live = _coerce_like(target, snapshot)
        assert type(live) is type(target)
        live[0]["items"][0][0] = 4
        assert snapshot[0]["items"][0][0] == 1
    nested = _coerce_like(([0],), np.array([[5]]))
    assert isinstance(nested, tuple) and isinstance(nested[0], list)
    assert nested == ([5],)


def test_reusing_one_donor_for_two_assignments(tmp_path):
    path = tmp_path / "kernel.py"
    path.write_text("def kernel(x):\n    a = x.copy()\n    b = x.copy()\n"
                    "    a[0] += 1\n    return a + b\n")
    donor = np.array([3.0])
    for _ in range(2):
        trace = run_traced(str(path), "kernel", np.zeros(1), module_name="test",
                           interventions={0: donor, 1: donor})
        np.testing.assert_array_equal(trace[-1].value, [7])
        np.testing.assert_array_equal(donor, [3])


def test_object_input_and_scalar_donor_survive_nested_mutation(tmp_path):
    path = tmp_path / "kernel.py"
    path.write_text("def kernel(x):\n    a = x[0]\n    a['items'].append(2)\n"
                    "    return len(a['items'])\n")
    x = np.empty(1, dtype=object)
    x[0] = {"items": [0]}
    original = run_traced(str(path), "kernel", x, module_name="original")
    donor = original[0].value
    changed = run_traced(str(path), "kernel", x, module_name="changed",
                         interventions={0: donor})
    assert changed[-1].value.item() == 2
    assert x[0]["items"] == donor.item()["items"] == [0]


def test_rejected_candidates_cannot_change_base_alignment(tmp_path, monkeypatch):
    left, right = tmp_path / "left.py", tmp_path / "right.py"
    left.write_text("def kernel(x):\n    a = x.copy()\n    b = a.copy()\n    return b\n")
    right.write_text("def kernel(x):\n    a = x.copy()\n    b = a.copy()\n"
                     "    b[0] += 1\n    return b\n")
    req = CompareRequest(str(left), str(right), "kernel", 1, [1], 0, 0,
                         method="lcs", input_values=[[1]])
    baseline = trace_compare.compare_trace(req)
    assert baseline.samples[0].pop("search")["attempted"] == 0

    def check_replay():
        result = trace_compare.compare_trace(req)
        assert result.samples[0].pop("search")["attempted"] == 8
        assert result == baseline

    req.method = "brute_force_intervention"
    check_replay()
    from numerical_diff import intervention
    indexes = intervention._assignment_indexes
    monkeypatch.setattr(intervention, "_assignment_indexes", lambda t: indexes(t)[::-1])
    check_replay()


def test_torch_live_tensor_is_independent():
    torch = pytest.importorskip("torch")
    donor = TraceStep(1, np.array([3.0])).value
    target = torch.zeros(1, dtype=torch.float64)
    live = _coerce_like(target, donor)
    assert live.device == target.device and live.dtype == target.dtype
    live.add_(2)
    assert live.item() == 5 and donor.item() == 3


def test_jax_live_array_is_independent():
    jnp = pytest.importorskip("jax.numpy")
    donor = np.array([3.0], dtype=np.float32)
    target = jnp.zeros(1, dtype=jnp.float32)
    live = _coerce_like(target, donor)
    assert live.sharding == target.sharding and live.dtype == target.dtype
    donor[0] = 9
    assert live.item() == 3


@pytest.mark.parametrize("future,expected", [("", 1), ("from __future__ import annotations\n", 0)])
def test_source_module_semantics(tmp_path, future, expected):
    from numerical_diff.instrument import run_untraced
    path = tmp_path / "kernel.py"
    path.write_text(future + "import sys\nfrom pathlib import Path\n"
                    "def kernel(x: float):\n"
                    "    assert Path(__file__).name == 'kernel.py'\n"
                    "    assert sys.modules[__name__].kernel is kernel\n"
                    "    return int(kernel.__annotations__['x'] is float)\n", encoding="utf-8")
    args = str(path), "kernel", np.asarray(0.)
    assert run_untraced(*args, module_name="plain") == expected
    assert run_traced(*args, module_name="observed")[-1].value == expected


def test_numpy_and_random_state_restored_even_after_failure(tmp_path):
    import random
    path = tmp_path / "kernel.py"
    source = ("import numpy as np, random\nnp.seterr(divide='raise')\n"
              "np.set_printoptions(formatter={'float_kind': lambda v: 'XXX'})\n"
              "np.random.seed(17)\nrandom.seed(97)\n")
    opts = np.get_printoptions()
    errors = np.geterr()
    state = np.random.get_state()
    rng = random.getstate()
    for body in ("return x", "raise KeyError(1)"):
        path.write_text(source + "def kernel(x): " + body, encoding="utf-8")
        if body.startswith("raise"):
            with pytest.raises(KeyError):
                run_traced(str(path), "kernel", np.ones(1), module_name="fail")
        else:
            run_traced(str(path), "kernel", np.ones(1), module_name="ok")
        assert np.geterr() == errors and np.get_printoptions() == opts
        np.testing.assert_equal(state, np.random.get_state())
        assert random.getstate() == rng


def test_torch_state_restored(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "kernel.py"
    path.write_text("import torch\ntorch.set_default_dtype(torch.float64)\n"
                    "torch.manual_seed(11)\ntorch.set_grad_enabled(False)\n"
                    "def kernel(x): return torch.rand(1)", encoding="utf-8")
    dtype, rng, grad = torch.get_default_dtype(), torch.get_rng_state(), torch.is_grad_enabled()
    run_traced(str(path), "kernel", np.ones(1), module_name="torch_test")
    assert torch.get_default_dtype() == dtype and torch.equal(torch.get_rng_state(), rng)
    assert torch.is_grad_enabled() == grad


def test_jax_configuration_restored(tmp_path):
    jax = pytest.importorskip("jax")
    path = tmp_path / "kernel.py"
    old = jax.config.values["jax_enable_x64"]
    path.write_text(f"import jax\njax.config.update('jax_enable_x64', {not old})\n"
                    "def kernel(x): return x", encoding="utf-8")
    run_traced(str(path), "kernel", np.ones(1), module_name="jax_test")
    assert jax.config.values["jax_enable_x64"] == old


@pytest.mark.parametrize("target,donor", [
    (1, 0.5), (np.int8(1), 128), (np.uint8(1), -1), (1., 1+1j),
    (np.float16(1), 1e7), (np.float32(1), 2**24+1), (False, 2),
])
def test_reject_lossy_cast(target, donor):
    from numerical_diff.intervention import InvalidIntervention
    with pytest.raises(InvalidIntervention):
        _coerce_like(target, np.asarray(donor))


@pytest.mark.parametrize("framework,change,check", [
    ("torch", "lib.set_default_dtype(lib.float64)", "lib.get_default_dtype() == lib.float32"),
    ("jax", "lib.config.update('jax_enable_x64', True)", "not lib.config.jax_enable_x64"),
])
@pytest.mark.parametrize("fail", [False, True])
def test_dynamic_first_import(tmp_path, framework, change, check, fail):
    import importlib.util
    import os
    import subprocess
    import sys

    if importlib.util.find_spec(framework) is None:
        pytest.skip(f"{framework} unavailable")
    path = tmp_path / "target.py"
    body = "raise RuntimeError(123)" if fail else "return x"
    path.write_text(f"from importlib import import_module as load\nlib = load({framework!r})\n"
                    f"{change}\ndef kernel(x): {body}\n", encoding="utf-8")
    script = f"""
import sys, numpy as np
from numerical_diff.instrument import run_traced
assert '{framework}' not in sys.modules
before = list(sys.meta_path)
try:
    run_traced({str(path)!r}, 'kernel', np.ones(1), module_name='example')
except RuntimeError as exc:
    assert {fail} and exc.args == (123,)
else:
    assert not {fail}
assert sys.meta_path == before
import {framework} as lib
assert {check}
"""
    subprocess.run([sys.executable, "-c", script], check=True,
                   env=dict(os.environ, JAX_ENABLE_X64="0"))


@pytest.mark.parametrize("framework,source,expected", [
    ("locals", "def kernel(x):\n    a = 1\n    return len(locals())", 2),
    ("finally", """def kernel(x):
    try:
        return 1
    finally:
        return len(vars())
""", 1),
    ("torch", """import torch
def kernel(x):
    a = torch.ones(1)
    try:
        a.resize_(4).fill_(3)
    except RuntimeError:
        return 0
    return a.sum()
""", 12),
    ("torch_grad", """import torch
def kernel(x):
    a = torch.tensor([2., 3.], requires_grad=True)
    b = a.view(-1)
    c = (b*b).sum()
    c.backward()
    return a.grad
""", [4., 6.]),
    ("torch_alias", """import torch
def kernel(x):
    a = torch.arange(4.)
    b = a[::2]
    b.add_(10)
    return a
""", [10, 1, 12, 3]),
    ("numpy", """import numpy as np
def kernel(x):
    a = np.arange(6, dtype=np.int16)
    b = a[::-2]
    b += 2
    a.setflags(write=False)
    return a
""", [0, 3, 2, 5, 4, 7]),
    ("jax", """import jax
import jax.numpy as jnp
def kernel(x):
    a = jax.device_put(jnp.arange(3, dtype=jnp.float32))
    b = a.at[1].set(5)
    return a+b
""", [0., 6., 4.]),
])
def test_framework_semantics(tmp_path, framework, source, expected):
    from numerical_diff.instrument import TARGET_MODULE, run_untraced
    if framework.startswith("torch") or framework == "jax":
        pytest.importorskip(framework.split("_")[0])
    path = tmp_path / "kernel.py"
    path.write_text(source)
    args = (str(path), "kernel", np.ones(2))
    plain = run_untraced(*args, module_name=TARGET_MODULE)
    trace = run_traced(*args, module_name=TARGET_MODULE)
    plain = plain.detach().cpu().numpy() if hasattr(plain, "detach") else np.asarray(plain)
    np.testing.assert_array_equal(plain, expected)
    np.testing.assert_array_equal(trace[-1].value, plain)
    assert trace[-1].value.dtype == plain.dtype
    if framework in {"numpy", "torch_alias", "jax"}:
        np.testing.assert_array_equal(trace[0].value, np.arange(len(expected)))


def _compare_bodies(tmp_path, left, right):
    paths = [tmp_path / name for name in ("left.py", "right.py")]
    for path, body in zip(paths, (left, right)):
        path.write_text("import numpy as np\ndef kernel(x):\n    " + body.replace("\n", "\n    "))
    return trace_compare.compare_trace(CompareRequest(*map(str, paths), "kernel", 1, [1], 0, 0))


@pytest.mark.parametrize("wrapper", ["np.array", "torch.tensor"])
def test_wrapped_integer_precision(tmp_path, wrapper):
    prefix = ""
    if wrapper.startswith("torch"):
        pytest.importorskip("torch")
        prefix = "import torch\n"
    body = prefix + "return [(" + wrapper + "(2**53 + {}), 0.)]"
    result = _compare_bodies(tmp_path, body.format(1), body.format(0))
    assert not result.equivalent and result.output_max_abs_error == 1


@pytest.mark.parametrize("expr", ["np.ma.masked", "[np.ma.masked, 1.]",
                                  "np.ma.array([1,2], mask=[True,False])"])
def test_masks_are_not_silently_discarded(tmp_path, expr):
    with pytest.raises(ValueError, match="MaskedArray"):
        _compare_bodies(tmp_path, "return " + expr, "return 0")


def test_torch_grad_flag_cannot_manufacture_agreement(tmp_path):
    torch = pytest.importorskip("torch")
    body = "import torch\na=torch.ones(1,requires_grad={})\nreturn a.sum() if a.requires_grad else 0"
    result = _compare_bodies(tmp_path, body.format(True), body.format(False))
    assert not result.equivalent and not result.trace_equivalent
    assert result.samples[0]["intervention"] is None
    from numerical_diff.intervention import InvalidIntervention

    leaf = torch.ones(1, requires_grad=True)
    live = _coerce_like(leaf, np.array([3.]))
    (live * live).sum().backward()
    assert live.requires_grad and live.grad.item() == 6 and leaf.grad is None
    with pytest.raises(InvalidIntervention, match="autograd"):
        _coerce_like(leaf * 2, np.array([3.]))


@pytest.mark.parametrize("framework,expr", [
    ("torch", "torch.tensor([2.], dtype=torch.bfloat16)"),
    ("jax", "jax.numpy.array([2.], dtype=jax.numpy.bfloat16)"),
])
def test_bfloat16_intervention(tmp_path, framework, expr):
    pytest.importorskip(framework)
    body = "import " + framework + "\na=" + expr + "\nreturn a+a"
    result = _compare_bodies(tmp_path, body, body.replace("[2.]", "[3.]"))
    assert not result.equivalent and result.output_max_abs_error == 2
    sample = result.samples[0]
    assert sample["intervention"]["donor_dtype"] == "bfloat16"
    assert sample["intervention"]["injected_dtype"] == "bfloat16"
    assert sample["alignment"][0]["left"]["dtype"] == "bfloat16"


@pytest.mark.parametrize("framework,body", [
    ("numpy", "a=np.arange(4.)\nb=a[::2]\nb += 5\nreturn a"),
    ("numpy_matrix", "a=np.array([[1,2]]).view(np.matrix)\nreturn (a*a.T)[0,0]"),
    ("nested", "a=([np.array(2**53+1),0.],)\nreturn a[0][0].item() - 2**53"),
    ("torch_grad", "import torch\na=torch.tensor([2.], requires_grad=True)\nb=(a*a).sum()\nb.backward()\nreturn a.grad"),
    ("torch_alias", "import torch\na=torch.arange(4.)\nb=a[::2]\nb.add_(5)\nreturn a"),
    ("torch_bf16", "import torch\na=torch.ones(2,dtype=torch.bfloat16)\nreturn a if a.dtype==torch.bfloat16 else 0"),
    ("jax", "import jax.numpy as jnp\na=jnp.array(2.)\nb=a+1\nreturn b.weak_type"),
    ("jax_bf16", "import jax.numpy as jnp\na=jnp.ones(2,dtype=jnp.bfloat16)\nreturn a if a.dtype==jnp.bfloat16 else 0"),
])
@pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning")
def test_identity_intervention(tmp_path, framework, body):
    from numerical_diff.compare import _as_numpy
    from numerical_diff.instrument import run_untraced, TARGET_MODULE
    if framework.startswith(("torch", "jax")):
        pytest.importorskip(framework.split("_")[0])
    path = tmp_path / "kernel.py"
    path.write_text("import numpy as np\ndef kernel(x):\n    " + body.replace("\n", "\n    "))
    args = (str(path), "kernel", np.ones(1))
    plain = _as_numpy(run_untraced(*args, module_name=TARGET_MODULE))
    original = run_traced(*args, module_name=TARGET_MODULE)
    np.testing.assert_array_equal(original[-1].value, plain)
    assert original[0].kind == "assignment"
    for i, step in enumerate(original):
        if step.kind != "assignment":
            continue
        replay = run_traced(*args, module_name=TARGET_MODULE, interventions={i: step.value})
        np.testing.assert_array_equal(replay[i].injected, step.value)
        assert not np.shares_memory(replay[i].injected, step.value)
        assert len(replay) == len(original)
        for before, after in zip(original, replay):
            assert (before.kind, before.line, before.value.dtype) == (after.kind, after.line, after.value.dtype)
            np.testing.assert_array_equal(before.value, after.value)


def test_matrix_and_read_only_replacement():
    target = np.array([[1, 2]]).view(np.matrix)
    target.setflags(write=False)
    donor = np.array([[3, 4]])
    live = _coerce_like(target, donor)
    assert type(live) is np.matrix and not live.flags.writeable
    assert not np.shares_memory(live, donor)
    np.testing.assert_array_equal(live, donor)


@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_bfloat16_checked_rounding(framework):
    from numerical_diff.intervention import InvalidIntervention

    lib = pytest.importorskip("jax.numpy" if framework == "jax" else "torch")
    target = lib.ones(1, dtype=lib.bfloat16)
    rounded = _coerce_like(target, np.array([257.]))
    assert rounded.dtype == target.dtype and rounded.item() == 256.
    for donor in (np.array([257]), np.array([np.finfo(np.float32).max])):
        with pytest.raises(InvalidIntervention):
            _coerce_like(target, donor)


def test_input_mask_rejected(tmp_path):
    path = tmp_path / "kernel.py"
    path.write_text("def kernel(x): return x")
    req = CompareRequest(str(path), str(path), "kernel", 1, [1], 0, 0,
                         input_values=[np.ma.array([1.], mask=[True])])
    with pytest.raises(ValueError, match="MaskedArray"):
        trace_compare.compare_trace(req)


def test_compilation_cache_is_scoped_and_keeps_replays_fresh(tmp_path, monkeypatch):
    from numerical_diff import instrument
    from unittest.mock import Mock

    source = """state = []
def kernel(x):
    state.append(1)
    a = x + len(state)
    return a
"""
    left, right = tmp_path / "left.py", tmp_path / "right.py"
    for path in (left, right):
        path.write_text(source)
    compile_target = Mock(wraps=instrument._compile_target)
    monkeypatch.setattr(instrument, "_compile_target", compile_target)
    req = CompareRequest(str(left), str(right), "kernel", 20, [1], 0, 0, input_values=[[0]] * 20)
    result = trace_compare.compare_trace(req)
    assert result.equivalent and result.samples_checked == 20
    assert {s["original_outputs"]["left"] for s in result.samples} == {"[1.]"}
    assert compile_target.call_count == 2
    right.write_text(source.replace("x + len(state)", "x + 3") + "\n")
    changed = trace_compare.compare_trace(req)
    assert not changed.equivalent and changed.output_max_abs_error == 2
    assert changed.samples[0]["search"]["attempted"] == 2
    assert compile_target.call_count == 4


@pytest.mark.parametrize("replacement", [None, 1., 9.])
def test_snapshot_copy_count_and_ownership(tmp_path, monkeypatch, replacement):
    from numerical_diff import models
    from unittest.mock import Mock

    path = tmp_path / "kernel.py"
    path.write_text("def kernel(x):\n    a=x.copy()\n    return a\n")
    copy = Mock(wraps=models._copy_array)
    monkeypatch.setattr(models, "_copy_array", copy)
    x = np.ones(8)
    donor = np.full_like(x, replacement) if replacement is not None else None
    events = run_traced(str(path), "kernel", x, module_name="test",
                        interventions={0: donor} if donor is not None else None)
    snapshots = [events[0].value, events[1].value]
    if donor is not None:
        snapshots.append(events[0].injected)
    assert copy.call_count == len(snapshots)
    for i, array in enumerate(snapshots):
        assert not array.flags.writeable
        for other in snapshots[:i] + [x] + ([] if donor is None else [donor]):
            assert not np.shares_memory(array, other)
    x.fill(-1)
    if donor is not None:
        donor.fill(-1)
    np.testing.assert_array_equal(snapshots[0], np.ones(8))
    for array in snapshots[1:]:
        np.testing.assert_array_equal(array, np.full(8, replacement or 1))


def test_bitwise_identity_handles_strides_nan_payloads_and_zero():
    from numerical_diff.values import _same_bits

    a = np.arange(40000., dtype=np.float64).reshape(200, 200).T[::-1]
    b = a.copy()
    assert _same_bits(a, b)
    b[-1, -1] += 1
    assert not _same_bits(a, b)
    assert not _same_bits(np.array(0.), np.array(-0.))
    payloads = np.array([0x7ff8000000000001, 0x7ff8000000000002], dtype=np.uint64).view(float)
    assert _same_bits(payloads, payloads.copy())
    assert not _same_bits(payloads, payloads[::-1])
    assert not _same_bits(np.array([1], object), np.array([1], object))
