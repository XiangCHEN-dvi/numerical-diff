# Numerical Differencing Benchmark

Release 0.0.1 is a controlled, executable kernel suite: **36 cases**, three fixed
inputs per case, and three application domains. It is not a collection of
independent real-world bugs or a proof of optimal edit distance.

Each case owns its inputs and implementation files. Some cases intentionally
use identical inputs or formulas to control a single experimental variable.
Keep these files local so a case can be copied and replayed independently.
See the [design rationale](../docs/design/benchmark.md) for proposed extensions.

## Three Groups

The groups are defined by the layer at which a variation is intentionally
introduced. For a fixed input, an execution stack runs a program representation
of some abstract computation. Execution-stack cases change how an unchanged
program is executed; program-representation cases re-express an unchanged
computation; and program-logic cases change the computation itself. Inputs,
model parameters, random seeds, and external state are controls rather than
benchmark groups.

| Directory | Controlled difference | Source organization | Cases |
|---|---|---|---:|
| `execution_stack_variation/` | Same source under different execution environments | One `kernel.py`; two precision or operator-library profiles | 12 |
| `program_representation_variation/` | Same task across language/framework representations, plus controlled alternatives | Seven canonical implementations and seven equivalent or faulty variants per case | 7 |
| `program_logic_variation/` | Different computation or control flow | Two NumPy implementations; same CPU/runtime/float64 | 17 |

**Execution-stack variation** holds the abstract computation and program
representation fixed. Its sources include hardware; numerical formats and
arithmetic modes; operator or numerical libraries; collective communication
libraries; compilers and compilation configurations; interpreters and their
configurations; device drivers; and runtimes and execution configurations.
The current release instantiates four numerical-format cases and eight explicitly
simulated operator-library cases. The fault profiles bias NumPy's `exp`,
`matmul`, `max`, `sqrt`, `sin`, `divide`, `sum`, or `mean` result at evaluation time while leaving `kernel.py`
unchanged. They model deterministic numerical perturbations that can arise below
an unchanged program interface; they are harness fault models, not claims of
real NumPy defects or empirical tests of particular hardware or system
libraries. The iterative-accumulation case provides a stagnation
contrast: unit updates disappear at the selected magnitudes in float32, while
float64 reaches the mathematical target. The Newton case provides a nonlinear
contrast: float32 enters the exact 0/1 period-two orbit, while float64 converges
to the real root of a cubic.

**Program-representation variation** holds the abstract computation fixed but
changes how it is expressed in source. Its primary sources are programming
languages and numerical or machine-learning frameworks. The current group
includes three Python framework implementations: `numpy.py`, `pytorch.py`, and
`jax.py`, plus C, C++, Fortran, and Octave implementations. These seven canonical
implementations preserve a common staged specification. Each task also has one
controlled alternative in every ecosystem. Alternatives include both
semantics-preserving rewrites and intentional faults. `expected_output_class` records which implementations
should agree, so faulty variants are not validated against a false equality
contract. Alternatives are compared across ecosystems in the fixed cycle
NumPy--PyTorch--JAX--C--C++--Fortran--Octave--NumPy; they are never paired with
their own canonical implementation. PyTorch runs on CPU;
JAX explicitly enables float64 and runs eagerly on CPU, without JIT.
All three preserve the original assignment stages rather than substituting a
fused high-level operator. The runner checks framework-native outputs and CPU
placement, as well as float64 trace values. Missing frameworks are reported as
missing dependencies, never replaced by NumPy fallbacks.
The `.m` implementations run in GNU Octave, not proprietary MATLAB. C++ uses
the same arithmetic structure as C, not a separate algorithm. Changing language
also changes its compiler/runtime and sometimes math library; it is not a
pure causal experiment isolating syntax alone.

**Program-logic variation** changes the abstract computation while holding the
execution stack fixed as far as practical. Its sources are algorithmic choices
and semantically relevant code changes, including mathematical reformulations,
constants and operators, data and control flow, event insertion or removal, and
execution order. Merely translating unchanged logic into another language or
framework belongs to program-representation variation instead.

### Coverage

| Domain | Execution-stack cases | Program-representation cases | Program-logic cases |
|---|---|---|---|
| AI | Softmax; simulated `exp`, `matmul`, and `max` faults | Sigmoid, squared-error loss, self-attention | Stable/naive softmax, attention scaling, ReLU recovery, sigmoid sign |
| Scientific computing | Iterative accumulation, Newton iteration; simulated `sqrt`, `sin`, and `divide` faults | Polynomial, Euler integration | Horner/expanded polynomial, Euler sign, stencil boundary, threshold branch, dynamic loop occurrence, loop trip count |
| General numerical programs | Variance; simulated `sum` and `mean` faults | Compound interest, temperature conversion | One/two-pass variance, triangular sum, two rate changes, compensating changes, extra assignment, branch reconvergence, operation reordering |

Program-logic behaviors include different processes with equal outputs,
one local change with downstream propagation, natural recovery, multiple
independent changes, compensating changes, additional events, and divergent
control flow. Loop cases distinguish dynamic occurrences of one source line and
different trip counts. The branch case takes different paths and reconverges;
the reordering case swaps independent events and exposes the limitation of a
strictly sequential alignment. The triangular-sum case contrasts a linear-length
loop trace with Gauss's constant-length closed form while preserving exact output.
Labels apply to the supplied inputs, not all possible inputs.
For example, the ReLU inputs deliberately exercise recovery into the zero region.

Each case has `case.json`, `inputs.json`, and directly inspectable sources.
The manifest provides the index. Metadata records the factor, domain, task,
precision, tolerances, output relation, and optional intervention witness.
Inputs are persisted rather than resampled during evaluation.

The [self-attention case](program_representation_variation/self_attention/README.md) computes
scaled dot-product attention with Q=K=V, stable row-wise Softmax, and weighted
aggregation. It uses two tokens with two features, flattened in row-major order
to shape [4] for compatibility with the existing C/C++ ABI. This is a bounded
attention kernel, not a full Transformer or arbitrary-size attention backend.

## Run

From the repository root with its environment activated:

```bash
pip install -e ".[dev,cross-language]"
pip install torch jax
# External prerequisites: clang, clang++, gfortran, octave
python -m benchmarks.run
python -m benchmarks.run --group program_logic_variation
python -m benchmarks.run --case precision_variance
python -m benchmarks.run --group execution_stack_variation --method brute_force_intervention \
  --output reports/benchmark-precision-intervention.json
pytest
```

The default output is `reports/benchmark-results.json` with a Markdown summary
alongside it. Use a separate `--output` for a subset or another method to avoid
replacing the full report. Each case has a 180-second timeout (process group on POSIX, worker on Windows),
configurable with `--timeout`. Missing tools/dependencies, failed checks, and
timeouts remain explicit non-passing statuses; no unavailable hardware or language
execution is silently substituted. Each operator fault profile is a declared,
reproducible benchmark fixture. Any non-passing case causes a nonzero exit status.

Execution-stack and program-representation groups default to **LCS for fast
validation**. The program-logic group defaults to **brute_force_intervention**. Use `--method`
to run a uniform algorithm evaluation. Method names and timings are recorded
per case; these mixed defaults are not a fair cross-method performance study.
Timings are end-to-end comparison timings with reusable compiled backends,
not isolated solver microbenchmarks.

The 21 canonical cross-representation pairs and seven cyclic cross-ecosystem
alternative pairs are tested on all three inputs: 588 representation
comparisons, 36 execution-stack comparisons, and 51 program-logic comparisons,
**675 executed pair/input instances** in a complete run. Mechanical translations
and multiple inputs are not counted as separate independent kernels.

## What Is Validated

- Outputs against independent references, not the output of the diff solver.
  Decimal references use 60-digit arithmetic; attention uses scalar-loop math.
  References are projected to float64 for error reporting, not formal interval bounds.
- Each deliberately different implementation against its own mathematical
  specification, followed by the declared pairwise output relation.
- Shape-exact comparisons with recorded `rtol`/`atol`, no NaN equality.
- The dtype of every original Python assignment/return checkpoint; precision cases
  keep constants and reductions in the selected dtype, with one shared source.
- Python traced outputs against uninstrumented outputs on the same inputs.
- Every reported alignment match against full runtime values, replaying the
  selected intervention independently of the alignment algorithm.
- Known single/multiple-intervention witnesses and natural-recovery suffixes.

Precision cases in the execution-stack group share float64 master inputs, then cast to each dtype;
input and constant rounding are intentionally part of the precision difference.
float32 error is measured, not treated as a broken case. The float64 anchor must
meet the reference tolerance. Some inputs are exactly representable, so not every
precision comparison must differ. Catastrophic cancellation in the float32
variance case is intentional. Intermediate dtype checks do not establish the
hidden internal precision of system math-library routines.

## Interpretation and Limits

**Output equality is not trace equality.** The canonical program-representation
implementations expose the same ordered, whole-value algorithmic stages: C uses
the bundled `nd_array` value container, C++ uses Eigen, and the other ecosystems
use their native array values. Consequently, canonical traces can be compared at
one common event granularity. The native backend does not infer vector operations
from loops: ordinary C/C++ array-element assignments, including the alternative
implementations, remain scalar dynamic events. Such vectorized-versus-loop pairs
are granularity challenges and are not included in the canonical perfect-alignment
claim.

**A witness is not an optimum.** The current brute-force algorithm searches one
replacement at a time. Cases with two changes include a replayable two-replacement
witness to expose this limitation; all `minimum_edit_distance` fields remain
null. A passing case means its contracts and reported matches are validated, not
that the tool finds a globally minimal explanation or aligns every desirable row.
Assignment snapshots contain the value before replacement; suffix checks start
after the replaced event(s).

The benchmark is the sole maintained case collection. Small regression fixtures
live directly in tests, independently of benchmark source paths. Historical demo
cases are not a second dataset or an additional coverage claim.

This initial suite has small deterministic kernels and three inputs each. It
does not yet cover large models, nondeterminism, mixed precision, non-finite
values, broad input distributions, or arbitrary syntax in each language.
Any future train/test split should group related mathematical tasks across all
three directories to prevent family leakage. Further work includes proven
small-instance edit-distance oracles and scalable parameterized workloads.
