from pathlib import Path
import itertools
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from numerical_diff.backends import backend_session, executable, find_tool, language_for, prepared
from numerical_diff.compare import CompareRequest
from numerical_diff.instrument import TARGET_MODULE, run_traced, run_untraced
from numerical_diff.trace_compare import compare_trace

SOURCES = {
    "py": "def kernel(x):\n    a = x + 2.0\n    b = a * 2.0\n    c = b - 4.0\n    return c\n",
    "c": "double kernel(double x) {\n double a,b,c;\n a=x+2.0;\n b=a*2.0;\n c=b-4.0;\n return c;\n}\n",
    "cpp": "double kernel(double x) {\n double a=x+2.0;\n double b=a*2.0;\n double c=b-4.0;\n return c;\n}\n",
    "f90": "function kernel(x) result(c)\n real(8),intent(in)::x\n real(8)::a,b,c\n a=x+2.0d0\n b=a*2.0d0\n c=b-4.0d0\nend function\n",
    "m": "function c = kernel(x)\n a=x+2.0;\n b=a .* 2.0;\n c=b-4.0;\nend\n",
}
def source_file(tmp_path, extension, source=None):
    language = language_for(f"kernel.{extension}")
    if language != "python" and not find_tool(language):
        pytest.skip(f"Missing runtime: {language}")
    if extension == "f90":
        pytest.importorskip("fparser")
    if extension == "m":
        pytest.importorskip("tree_sitter_matlab")
    path = tmp_path / f"kernel.{extension}"
    path.write_text(source or SOURCES[extension])
    return str(path)


@pytest.mark.parametrize("extension", SOURCES)
def test_live_intervention_and_original_snapshot(tmp_path, extension):
    path = source_file(tmp_path, extension)
    with backend_session():
        original = run_traced(path, "kernel", np.asarray(1.0), module_name="original")
        changed = run_traced(path, "kernel", np.asarray(1.0), module_name="changed",
                             interventions={0: np.asarray(2.0)})
        for i, step in enumerate(original[:-1]):
            replay = run_traced(path, "kernel", np.asarray(1.), module_name=TARGET_MODULE,
                                interventions={i: step.value})
            assert replay[i].injected.item() == step.value.item()
            assert [(s.line, s.kind, s.value.dtype, s.value.item()) for s in replay] == [
                (s.line, s.kind, s.value.dtype, s.value.item()) for s in original]
        assert [float(s.value) for s in original] == [3, 6, 2, 2]
        assert [float(s.value) for s in changed] == [3, 4, 0, 0]
        assert changed[0].injected.item() == 2 and not changed[0].injected.flags.writeable
        assert all(step.injected is None for step in original + changed[1:])
        assert [s.kind for s in changed] == ["assignment"] * 3 + ["return"]
        if extension != "py":
            assert prepared(path, "kernel") is prepared(path, "kernel")


@pytest.mark.parametrize("extension", ["c", "cpp", "f90", "m"])
def test_compare_trace_cross_language(tmp_path, extension):
    left = tmp_path / "left.py"
    left.write_text(SOURCES["py"].replace("2.0\n", "1.0\n", 1))
    right = source_file(tmp_path, extension)
    req = CompareRequest(str(left), right, "kernel", 1, [], 1e-5, 1e-7)
    result = compare_trace(req)
    assert result.equivalent is False
    assert result.samples[0]["intervention"] is not None
    assert result.samples[0]["alignment"][-1]["tag"] == "match"
    assert result.function_ranges["right"]["start"] == 1
    assert result.languages["right"] == {"c": "c", "cpp": "cpp", "f90": "fortran", "m": "octave"}[extension]


@pytest.mark.parametrize("extension", ["f90", "m"])
def test_matrix_trace_shape_order_and_intervention(tmp_path, extension):
    source = SOURCES[extension]
    if extension == "f90":
        source = source.replace("::x\n", "::x(:,:)\n").replace(
            "::a,b,c", "::a(size(x,1),size(x,2)),b(size(x,1),size(x,2)),c(size(x,1),size(x,2))")
    path = source_file(tmp_path, extension, source)
    x = np.arange(6.0).reshape(2, 3)
    with backend_session():
        trace = run_traced(path, "kernel", x, module_name="matrix",
                           interventions={0: x + 1})
    np.testing.assert_array_equal(trace[0].value, x + 2)
    np.testing.assert_array_equal(trace[0].injected, x + 1)
    np.testing.assert_array_equal(trace[-1].value, (x + 1) * 2 - 4)
    assert trace[-1].value.shape == (2, 3)


@pytest.mark.parametrize("extension", ["c", "cpp"])
def test_native_array_abi_and_loop_events(tmp_path, extension):
    source = """void kernel(const double *x, double *out, int n) {
    for(int i=0;i<n;i++) {
        out[i]=x[i]+1.0;
    }
}
"""
    path = source_file(tmp_path, extension, source)
    trace = run_traced(path, "kernel", np.arange(3.0), module_name="vector",
                       interventions={1: np.asarray(10.0)})
    assert len(trace) == 4
    assert [s.line for s in trace[:3]] == [3, 3, 3]
    np.testing.assert_array_equal(trace[-1].value, [1, 10, 3])


@pytest.mark.parametrize("extension", ["c", "cpp", "f90", "m"])
def test_reject_unsupported_assignment_target(tmp_path, extension):
    bad = {"c": "double kernel(double x){ double a[2]; a[0]=x; a[x++]=1; return a[0]; }",
           "cpp": "double kernel(double x){ double a[2]; a[0]=x; a[x++]=1; return a[0]; }",
           "f90": SOURCES["f90"].replace("a=x+2.0d0", "a(1)=x+2.0d0"),
           "m": SOURCES["m"].replace("a=x+2.0", "a(1)=x+2.0")}
    path = source_file(tmp_path, extension, bad[extension])
    with pytest.raises((ValueError, RuntimeError)):
        run_traced(path, "kernel", np.asarray(1.0), module_name="bad")


@pytest.mark.parametrize("left_ext,right_ext", list(itertools.combinations(SOURCES, 2)))
def test_every_language_pair_agrees_without_intervention(tmp_path, left_ext, right_ext):
    left = source_file(tmp_path, left_ext)
    right = source_file(tmp_path, right_ext)
    req = CompareRequest(left, right, "kernel", 2, [], 1e-5, 1e-7, method="lcs")
    result = compare_trace(req)
    assert result.trace_equivalent
    assert result.equivalent
    assert result.samples_checked == 2


@pytest.mark.parametrize("extension", SOURCES)
def test_multiple_interventions_and_unreachable_targets(tmp_path, extension):
    path = source_file(tmp_path, extension)
    with backend_session():
        trace = run_traced(path, "kernel", np.asarray(1.0), module_name="multiple",
                           interventions={0: np.asarray(2.0), 1: np.asarray(10.0)})
        assert [float(s.value) for s in trace] == [3, 4, 6, 6]
        with pytest.raises(ValueError, match="not an executed assignment"):
            run_traced(path, "kernel", np.asarray(1.0), module_name="unreached",
                       interventions={100: np.asarray(2.0)})


@pytest.mark.parametrize("extension", SOURCES)
def test_intervention_changes_control_flow_and_trace_length(tmp_path, extension):
    native = """double kernel(double x) {
 double a,b,c;
 a=x+1;
 if(a>2) { b=7; b=b+1; } else { b=3; }
 c=b-4;
 return c;
}
"""
    sources = {
        "py": "def kernel(x):\n    a=x+1\n    if a>2:\n        b=7\n        b=b+1\n"
              "    else:\n        b=3\n    c=b-4\n    return c\n",
        "c": native, "cpp": native,
        "f90": "function kernel(x) result(c)\n real(8)::x,a,b,c\n a=x+1\n"
               " if(a>2) then\n b=7\n b=b+1\n else\n b=3\n end if\n c=b-4\nend function\n",
        "m": "function c=kernel(x)\n a=x+1;\n if a>2\n b=7;\n b=b+1;\n"
             " else\n b=3;\n end\n c=b-4;\nend\n",
    }
    path = source_file(tmp_path, extension, sources[extension])
    plain = plain_scalar(tmp_path, path, extension, 1.0)
    plain_other_branch = plain_scalar(tmp_path, path, extension, 4.0)
    with backend_session():
        original = run_traced(path, "kernel", np.asarray(1.0), module_name=TARGET_MODULE)
        other = run_traced(path, "kernel", np.asarray(4.0), module_name=TARGET_MODULE)
        changed = run_traced(path, "kernel", np.asarray(1.0), module_name=TARGET_MODULE,
                             interventions={0: np.asarray(5.0)})
    assert original[-1].value == plain
    assert changed[-1].value == other[-1].value == plain_other_branch
    assert [float(s.value) for s in original] == [2, 3, -1, -1]
    assert [float(s.value) for s in changed] == [2, 7, 8, 4, 4]


@pytest.mark.parametrize("extension", ["c", "cpp", "f90", "m"])
def test_stdio_cross_language_request(tmp_path, extension):
    left = source_file(tmp_path, "py")
    right = source_file(tmp_path, extension)
    request = dict(left_path=left, right_path=right, function_name="kernel",
                   input_shape=[], num_samples=1, method="lcs")
    proc = subprocess.run([sys.executable, "-m", "numerical_diff.server", "--stdio"],
                          input=json.dumps(request) + "\n", text=True, capture_output=True,
                          timeout=60, check=True)
    response = json.loads(proc.stdout)
    assert response["status"] == "ok", response
    assert response["result"]["trace_equivalent"] is True
    assert response["result"]["languages"]["right"] != "python"


def test_missing_tool_is_an_error(monkeypatch, tmp_path):
    path = tmp_path / "kernel.c"
    path.write_text(SOURCES["c"])
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="Missing tool"):
        run_traced(str(path), "kernel", np.asarray(1.0), module_name="missing")


@pytest.mark.parametrize("extension", ["c", "cpp"])
def test_native_integer_cast_cannot_manufacture_agreement(tmp_path, extension):
    from numerical_diff.intervention import InvalidIntervention
    source = "double kernel(double x) {int a=9; return a;}"
    path = source_file(tmp_path, extension, source)
    with pytest.raises(InvalidIntervention, match="integer replacement"):
        run_traced(path, "kernel", np.asarray(0.), module_name="int_cast",
                   interventions={0: np.asarray(0.5)})
    left = tmp_path / "left.py"
    left.write_text("def kernel(x):\n    a = 0.5\n    return a * 0\n", encoding="utf-8")
    result = compare_trace(CompareRequest(str(left), path, "kernel", 1, [], 0, 0))
    assert not result.equivalent
    assert result.samples[0]["intervention"] is None
    assert result.samples[0]["search"]["failed"] == 1


def plain_scalar(tmp_path, path, extension, x):
    """Run original source directly, without any trace runtime or rewriting."""
    if extension == "py":
        return run_untraced(path, "kernel", np.asarray(x), module_name=TARGET_MODULE)
    if extension == "m":
        cmd = [executable(language_for(path)), "--no-init-file", "--no-site-file", "--quiet",
               "--eval", f"printf('%.17g',kernel({x}))"]
    else:
        driver = tmp_path / ("plain." + extension)
        if extension == "f90":
            driver.write_text(f"program plain\nprint *, kernel({x}d0)\ncontains\n"
                              + Path(path).read_text() + "\nend program\n")
        else:
            driver.write_text(f'#include <stdio.h>\n#include "kernel.{extension}"\n'
                              f'int main(void){{printf("%.17g",kernel({x}));}}\n')
        binary = tmp_path / ("plain.exe" if sys.platform == "win32" else "plain")
        subprocess.run([executable(language_for(path)), "-O0", str(driver), "-o", str(binary)],
                       cwd=tmp_path, check=True, timeout=60)
        cmd = [str(binary)]
    return float(subprocess.check_output(cmd, cwd=tmp_path, text=True, timeout=30))


@pytest.mark.parametrize("extension", SOURCES)
def test_live_intervention_preserves_plain_output(tmp_path, extension):
    path = source_file(tmp_path, extension)
    x = -1.25
    plain = plain_scalar(tmp_path, path, extension, x)
    args = (path, "kernel", np.asarray(x))
    with backend_session():
        original = run_traced(*args, module_name=TARGET_MODULE)
        changed = run_traced(*args, module_name=TARGET_MODULE, interventions={0: np.asarray(7.)})
        repeated = run_traced(*args, module_name=TARGET_MODULE)
    assert plain == original[-1].value == repeated[-1].value == 2*x
    assert [s.value.item() for s in changed] == [x+2, 14, 10, 10]


@pytest.mark.parametrize("extension", ["c", "cpp"])
@pytest.mark.parametrize("op", ["=", "+="])
def test_native_array_abi_self_index(tmp_path, extension, op):
    path = source_file(tmp_path, extension, """
double kernel(double x) {
    int a[2];
    a[0]=0;
    a[1]=5;
    a[a[0]] OP 1;
    return a[0];
}
""".replace("OP", op))
    plain = plain_scalar(tmp_path, path, extension, 1.0)
    args = (path, "kernel", np.asarray(1.0))
    with backend_session():
        original = run_traced(*args, module_name=TARGET_MODULE)
        changed = run_traced(*args, module_name=TARGET_MODULE, interventions={2: np.asarray(9)})
    assert plain == original[-1].value == original[2].value == 1
    assert changed[2].value == 1 and changed[-1].value == 9


@pytest.mark.parametrize("decl,shape,wrong", [
    ("real(8),intent(in)::x(2)", (2,), [(3,), (1,)]),
    ("real(8)::x\ndimension x(2)", (2,), [(3,), (1,)]),
    ("real(8),dimension(0:1,-1:1),intent(in)::x", (2, 3), [(3, 2), (2, 4)]),
])
def test_fortran_fixed_input_shape(tmp_path, decl, shape, wrong):
    path = source_file(tmp_path, "f90", f"function kernel(x) result(y)\n{decl}\n"
                       "real(8)::y\ny=sum(x)\nend function\n")
    with backend_session():
        runner = prepared(path, "kernel")
        assert runner.run(np.ones(shape), {})[-1].value == np.prod(shape)
        for invalid in wrong:
            with pytest.raises(ValueError, match="shape"):
                runner.run(np.ones(invalid), {})


@pytest.mark.parametrize("bounds", ["*", "2+1"])
def test_fortran_unverified_extent_is_rejected(tmp_path, bounds):
    source = (f"function kernel(x) result(y)\nreal(8)::x({bounds}), y\n"
              "y=x(1)\nend function\n")
    path = source_file(tmp_path, "f90", source)
    with backend_session(), pytest.raises(ValueError, match="shape"):
        prepared(path, "kernel")


@pytest.mark.parametrize("extension", ["c", "cpp"])
def test_native_array_abi_rhs_changes_index(tmp_path, extension):
    path = source_file(tmp_path, extension, """
int change(int *a) { a[0]=1; return 7; }
double kernel(double x) {
    int a[2];
    a[0]=0;
    a[1]=5;
    a[a[0]]=change(a);
    return a[1];
}
""")
    expected = plain_scalar(tmp_path, path, extension, 1.0)
    observed = run_traced(path, "kernel", np.asarray(1.0), module_name=TARGET_MODULE)
    assert observed[2].value == 7
    assert observed[-1].value == expected


@pytest.mark.parametrize("extension", ["c", "cpp", "f90", "m"])
def test_cross_language_identifier_prefix(tmp_path, extension):
    comment = {"f90": "!", "m": "%"}.get(extension, "//")
    src = SOURCES[extension].replace("a=","second_value=").replace("b=a","b=second_value")
    if extension in {"c", "f90"}:
        src = src.replace("a,b,c", "second_value,b,c")
    src = comment + " nd_reserved in a comment\n" + src
    path = source_file(tmp_path, extension, src)
    steps = run_traced(path, "kernel", np.asarray(1.), module_name=TARGET_MODULE)
    assert steps[-1].value == 2
    path = source_file(tmp_path, extension, src.replace("second_value", "nd_point"))
    with pytest.raises(ValueError, match="reserved"):
        run_traced(path, "kernel", np.asarray(1.), module_name=TARGET_MODULE)


@pytest.mark.parametrize("directive", ["#include <Eigen/Dense>", '# include "Eigen/Dense"'])
def test_native_eigen_local_header(tmp_path, directive):
    from numerical_diff.backends.native import _eigen_include
    try:
        _eigen_include()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    (tmp_path / "kernel.h").write_text("inline double twice(double x){return 2*x;}\n")
    path = source_file(tmp_path, "cpp", f'{directive}\n#include "kernel.h"\n'
                       'double kernel(double x){return twice(x);}\n')
    assert run_traced(path, "kernel", np.asarray(3.), module_name=TARGET_MODULE)[-1].value == 6


def test_native_alias_preserves_cpp_literals_and_directives():
    from numerical_diff.backends.native import _alias_identifiers, _uses_eigen

    prefix = ('// kernel\n/*\n#include <Eigen/Dense>\n*/\n#include "kernel.h"\n'
              'const char *s = R"tag("kernel")tag";\n')
    assert not _uses_eigen(prefix)
    assert _alias_identifiers(prefix + "double kernel(double);", "kernel", "n00000") == (
        prefix + "double n00000(double);")
