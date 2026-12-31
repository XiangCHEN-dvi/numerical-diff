# Cross-Language Numerical Diff

Cross-language execution is integrated into `run_traced`, `compare_trace`, the
CLI, stdio service, and the VS Code command. Both `lcs` and
`brute_force_intervention` use the same backend dispatch. No translation of
Fortran/C/C++ computations into Python is used.

## Setup and Execution

Install only the Python parser required by the language:
`pip install -e ".[fortran]"` or `pip install -e ".[octave]"`. The existing
`.[cross-language]` extra remains as a compatibility alias for both parser sets.
External executables must be on that process's PATH: `clang`, `clang++`,
`gfortran`, and `octave-cli` (or `octave`). On macOS, GCC from Homebrew supplies
GFortran. GDB is not needed. The canonical C++ benchmark implementations also
require Eigen headers (`brew install eigen` on macOS); set `EIGEN3_INCLUDE_DIR`
when they are outside the standard include locations.

Run `numerical-diff doctor` to list all available components, or select a
required backend such as `numerical-diff doctor --backend fortran`.

Use the same JSON request as for Python, with the actual source paths. For
example, from the repository root:

```sh
printf '%s\n' '{"left_path":"benchmarks/program_representation_variation/languages_sigmoid/numpy.py","right_path":"benchmarks/program_representation_variation/languages_sigmoid/c.c","function_name":"kernel","input_shape":[4],"num_samples":1,"method":"lcs"}' | .venv/bin/python -m numerical_diff.server --stdio
```

Open those two files in VS Code and run **Numerical Diff: Compare Functions in
Files**. Select `kernel` and input shape `[4]`. Consult the selected benchmark's
`inputs.json` and `case.json` for its input contract. Rebuild/reload the extension after
updating it. `numericalDiff.numSamples` configures the sample count; unset means
20 for Python pairs, 1 otherwise. Python's default shape can be configured with
`numericalDiff.inputShape`; external comparisons prompt explicitly.

The response includes `languages` and `function_ranges` alongside the existing
source-linked alignment and intervention provenance. `equivalent` still refers
to the original returns. A matched return under intervention does not change
that original-execution result.

## Supported Subsets

| Source | Runtime | Function interface and observations |
| --- | --- | --- |
| `.py` | Python | Existing AST backend and value adapters; unchanged |
| `.c` | Clang | Scalar assignments plus whole-value assignments to the bundled fixed-capacity `nd_array` container |
| `.cpp`, `.cc`, `.cxx` | Clang++ | Scalar assignments plus whole-value Eigen `ArrayXd`, `VectorXd`, and `MatrixXd` declarations |
| C/C++ array ABI | Clang/Clang++ | `void kernel(const double *x, double *out, int n)`; 1D input and same-length zero-initialized output; ordinary element writes remain scalar events |
| `.f90`, `.f95`, `.f03`, `.f08` | GFortran | One standalone function, one explicitly `real(8)` input/result, ranks 0--2; whole-variable assignments |
| `.m` | GNU Octave | One standalone function with one input and one output, explicit closing `end`; real `double`/`single` whole-variable assignments |

Names in the interfaces are illustrative; the selected function name is used
on both sides. C/C++ scalar kernels require `input_shape: []`. The array ABI
requires `[n]`. Fortran input rank must match its declaration. Fixed dimensions must
also match each extent, including when lower bounds differ from one. The
runner accepts signed integer literal bounds and assumed-shape inputs such
as `x(:,:)`. It rejects assumed-size inputs such as `x(*)` and fixed bounds
that require evaluating expressions before calling the function. A function can
return a scalar reduction of an array. Octave supports scalar, vector, and
matrix values; a column vector is serialized as rank 1 when input rank is 1.
Otherwise Octave arrays keep their two-dimensional shape (except scalars).
Consequently singleton dimensions are not fully interchangeable across languages.

Fortran modules, subroutines, derived types, pointers, declaration initializers,
indexed assignment targets, and single-line IF statements are rejected. Use
block IF and whole-array expressions for the supported subset. Only explicit
`real(8)`/`double precision` observed variables are supported; integer loop
indices are control bindings, not trace events.

Octave indexed/multiple-output assignments, nested functions, and recognized
global/persistent constructs are rejected. The MATLAB grammar is a third-party
syntax parser; grammar compatibility is not a guarantee of MATLAB runtime
compatibility. MATLAB itself is not an implemented execution backend.

C/C++ supports standalone `=`, `+=`, `-=`, `*=`, `/=` assignments to writable
`double`, `float`, or `int` variables and side-effect-free array element
targets. An indexed write captures its destination address once so tracing and
intervention use the same element even if the write changes its own index.
One initialized scalar declaration per statement is supported. In
addition, initialized declarations of the bundled C `nd_array` type and the
concrete Eigen dynamic array/vector/matrix types are observed and intervened on
as complete values. This support follows declared value types; it does not
recognize or aggregate matrix/vector operations implemented by scalar loops.
`for` control bindings are not trace events. Nested assignment expressions,
macro-expanded write sites, pointers as assignment targets, overloaded operators,
and arbitrary complex object operations are unsupported. Native source includes are
resolved against the source directory; custom compiler/linker flags are not yet
configurable. Helper function internals are not recursively instrumented.

These are source-level assignment traces, not complete memory-write traces.
Unobserved mutations inside library/helper calls, aliasing, and loop control
remain outside the event model. This implementation does not claim arbitrary
program coverage, optimized-binary equivalence, concurrency support, or an
optimal multi-intervention algorithm.

## Execution and Intervention Semantics

Clang JSON AST, fparser2, and tree-sitter-matlab identify source observation
sites. Instrumentation records the computed value before applying a configured
replacement. Later statements execute with the new live value. Dynamic indices
count executed events rather than source lines; changed branches generate new
trace lengths. Original values at edited sites remain in the report.

The search considers only identical shapes (including rank) in both directions.
A scalar and a one-element vector are distinct. Each recipient keeps its
supported container and data type. A fully matched baseline needs no reruns.

Values cross process boundaries as text with explicit rank, shape, and dtype.
Arrays use logical Fortran-order serialization and reconstruction, independent
of NumPy memory contiguity. Snapshots are stored in the common `TraceStep` format.
Returns are observations only, not intervention targets. C/C++ array ABI returns
are captured by the driver at function completion, with the closing source line.

Prepared executables/source trees are reused within one comparison and removed
afterward. Each rerun uses fresh process state, input, and intervention files.
External runs time out after 20 seconds; compilation times out after 60 seconds.
Trace hooks stop at 10,000 events. Missing tools, parse errors, incompatible
input ranks, and failed baseline runs are errors. The search counts invalid conversions
and failed target execution after injection as rejected candidates. Preparation,
timeout and malformed trace errors propagate to the caller. Each targeted assignment records the converted replacement in `TraceStep.injected`.
The selected intervention shows donor and converted value previews.

Only trusted source files should be compared: subprocess isolation and timeouts
are not a security sandbox, and user code can perform external side effects.
The independent executions also do not synchronize randomness or external state.

## Verification

Install the compilers, interpreters and parser extras before running the suite.
Missing toolchains cause individual skips. The tests compare original Python,
C, C++, Fortran and Octave output with traced output on both branches of a
conditional, then check a replacement and a fresh run after intervention.

```sh
.venv/bin/python -m pytest tests/test_cross_language.py
.venv/bin/python scripts/probe_language_backends.py --output language-backend-probe.json
.venv/bin/python -m benchmarks.run --group program_representation_variation --output program-representation-results.json
```

The suite checks all ten language pairs, scalar/array snapshots, genuine
intervention, altered control flow, invalid targets, missing tools, and stdio
requests. Benchmark reports record actual comparisons of seven canonical
software implementations plus one declared equivalent or faulty variant for
each ecosystem and task, including native-language pairs without a Python target.
