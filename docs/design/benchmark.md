# Numerical Differencing Benchmark Design

Implementation update: the executable release uses three groups defined by the
layer at which variation is introduced: execution stack, program representation,
and program logic. See [the benchmark](../../benchmarks/README.md) for the current
layout, cases, commands, validated guarantees, and limitations. The remainder is
the broader design rationale and future requirements, not a claim that all
proposed coverage or optimality oracles have been implemented.

## 1. Objective and Evaluation Unit

Evaluate whether a tool can observe numerical executions, compare them across
implementations, and produce a low-cost, replayable edit/intervention explanation.
Detecting different final outputs alone is insufficient.

A benchmark instance is

`(kernel family, implementation pair, environment pair, input, observation
profile, numerical policy, edit model, resource budget, oracle evidence)`.

The same implementation pair may agree on one input and diverge on another.
Labels therefore belong to instances, not unconditionally to source pairs.
Report kernel-family counts, pair counts, and executed-instance counts separately.
Random seeds and mechanical translations are not independent application cases.

## 2. Three Variation Groups

The taxonomy follows the first layer at which a difference is intentionally
introduced. For a fixed input, an execution stack runs a program representation
of an abstract computation. Input data, parameters, random seeds, and external
state are controls, not additional variation groups. Because real migrations
can change several components together, each case records a primary manipulated
factor and any coupled factors.

### A. Execution-Stack Variation

Hold the abstract computation and its program representation fixed, and change
how that unchanged program is executed. A comparison belongs here only when the
source-facing program interface remains unchanged.

| Source | Intended contrast | Required controls and disclosures |
| --- | --- | --- |
| Hardware | CPU/GPU, CPU architectures, GPU models, accelerators | Same source and nominal format; disclose device kernels, topology, and hidden arithmetic modes |
| Numerical format and arithmetic mode | FP64/FP32/FP16/BF16, mixed precision, rounding, FMA, flush-to-zero | Record storage, intermediate, and accumulation formats and preserve a common master input |
| Operator or numerical library | MKL/OpenBLAS, cuBLAS alternatives, different operator kernels | Keep the source API fixed; expose layout, accumulation, fusion, and library versions |
| Collective communication library | MPI/NCCL alternatives and versions | Fix communication operations and topology where possible; disclose reduction order and nondeterminism |
| Compiler and configuration | GCC/Clang, optimization levels, fast-math, vectorization | Record compiler versions, flags, targets, and link configuration |
| Interpreter and configuration | Interpreter implementations, versions, and modes | Keep source fixed; record interpreter and JIT settings |
| Device driver | GPU or accelerator driver versions | Record the driver and its compatibility with the selected runtime |
| Runtime and execution configuration | CUDA/ROCm, JIT/eager mode, fusion, thread count, scheduling | Pin other components where possible and distinguish deterministic differences from run-to-run variation |

Do not force a full Cartesian product. Use supported, meaningful contrasts and
publish the coverage matrix and missing cells. An unavailable GPU is a missing
environment, not a CPU simulation of a GPU case.

### B. Program-Representation Variation

Hold the abstract computation fixed while changing how it is expressed as a
program. The primary sources are programming languages and numerical or
machine-learning frameworks. Matched cases preserve the mathematical definition,
high-level stages, intended data dependencies, shapes, axes, parameters, inputs,
and numerical policy. Task-level similarity alone is insufficient.

| Source | Intended contrast | Required controls and disclosures |
| --- | --- | --- |
| Programming language | Python, C, C++, Fortran, MATLAB-compatible source | Match equations and stages; record unavoidable compiler, interpreter, runtime, and library changes |
| Framework | NumPy, PyTorch, JAX, TensorFlow, Taichi, or analogous systems | Match operator semantics and decomposition; record actual kernels and backend dependencies |

A language or framework migration normally changes parts of the execution stack
as a consequence. Such cases evaluate the complete representation migration,
not a pure causal effect of syntax. A rewrite that changes the algorithm,
control flow, or intended data dependencies belongs to program-logic variation.

The executable suite uses seven canonical representations per task to establish
the common staged specification. It adds one controlled alternative for every
task/ecosystem combination across NumPy, PyTorch, JAX, C, C++, Fortran, and Octave. Equivalent
alternatives test tolerance to representation-level restructuring; faulty
alternatives test localization when a representation departs from the common
specification. Output-equivalence classes are declared per implementation rather
than imposing one task-wide relation on both kinds of alternative. To keep the
comparison count linear while ensuring that alternative experiments remain
cross-language or cross-framework, the seven alternatives form the fixed cycle
NumPy--PyTorch--JAX--C--C++--Fortran--Octave--NumPy. Each directed successor
edge is evaluated once; no alternative is compared with its same-ecosystem
canonical implementation.

### C. Program-Logic Variation

Hold the execution stack fixed as far as practical and change the abstract
computation. Sources include algorithmic choices and semantically relevant code
changes: mathematical formulations, constants and operators, data and control
flow, event insertion or removal, and execution order. Not every textual edit
changes program logic; renaming, formatting, and faithful language/framework
translations are representation changes or no-op controls.

| Variant family | Construction | Evaluation purpose |
| --- | --- | --- |
| Rename/no-op control | Rename locals, adjust formatting/comments | Establish invariance to names and source formatting |
| Equivalent restructuring | Introduce/eliminate temporaries; split/merge expressions; independent statement reordering | Separate source-level event differences from numerical correctness |
| Different algorithms, accepted output agreement | Alternative evaluation orders, direct versus recurrence computations, stable versus naive formulas on specified inputs | Evaluate very different intermediate sequences without declaring either implementation defective |
| Local divergence with natural recovery | A changed intermediate is overwritten, clipped, or masked before later checkpoints | Require the unmodified common suffix to match; no intervention is needed for its recovery |
| One propagating change | One altered constant/operator influences many downstream values | Test whether one intervention explains a long divergent suffix |
| Several independent changes | Two or more discrepancies on independent computation paths | Test multi-intervention objectives rather than only the current single-intervention baseline |
| Interacting/compensating changes | Multiple altered operations cancel at the output or mask one another | Prevent final-output-only reasoning from missing internal differences |
| Control-flow divergence | Branch threshold or loop behavior changes | Exercise different path lengths, reachability, and intervention-induced path changes |
| Structural incompatibility | Different shape, axis, output structure, or update granularity | Require explicit incompatibility/gaps under the declared policy, not silent broadcasting |

Not every variant applies to every kernel. Forcing unnatural mutations only
to fill a table would reduce the benchmark's value.

A small secondary challenge set may combine multiple groups, reflecting, for
example, a framework migration accompanied by an algorithm change. Report it
separately rather than weakening the controls of the three primary groups.

## 3. Behavior Labels Are an Independent Axis

Record the following separately from the intended change factor:

- Original output agreement: exact, within tolerance, outside tolerance,
  structurally incompatible, or not observed because execution failed.
- Original intermediate behavior: agreeing, localized divergence, natural
  recovery, persistent propagation, repeated/ambiguous values, or different
  structure/control flow. Labels can coexist and depend on the input.
- Intervention response: none required, certified one-edit solution,
  certified multi-edit solution, known feasible upper bound only, no solution
  within an explicitly bounded model, or unknown.

Natural recovery and intervention-conditioned recovery must never be conflated.
Likewise, equal outputs do not imply zero assignment-trace edit distance, and
unequal outputs do not by themselves identify the first causal defect.

Include deliberately ambiguous zero/constant/repeated-value traces. Multiple
optimal alignments may be equally valid under the numerical objective. Do not
penalize a tool for failing to choose a human's preferred variable correspondence
unless that constraint is explicitly part of the benchmark's edit model.

## 4. Application Coverage

The following 30 kernel families are a proposed target, not a claim of current
backend coverage. Each family should have a small understandable kernel, an
application-motivated size, and explicit input preconditions.

| Domain | Candidate kernel families |
| --- | --- |
| AI / machine learning (10) | Dense affine layer; batched matrix multiplication; convolution; softmax; log-sum-exp/cross-entropy; layer normalization; self-attention; recurrent cell; pairwise distance/k-means update; gradient/optimizer update |
| Scientific computing (10) | Polynomial evaluation; quadrature; ODE stepping; stencil/heat diffusion; Jacobi iteration; triangular solve; Cholesky factorization; Gram-Schmidt orthogonalization; particle-force calculation; DFT/FFT |
| General numerical programs (10) | Running mean/variance; cumulative sums and moving averages; compound-interest/cash-flow computation; interpolation/resampling; geometric transforms; pixel/color arithmetic; histogram/binning; dynamic-programming costs; coordinate-distance calculations; checksums/integer recurrences |

Integer-only checksums and mixed-precision training are extension candidates,
not requirements the current real-valued adapters already satisfy. AI training
cases require controlled parameters, gradients, random masks, and state.
Large models are an extension, not the starting point: they make ground truth
and alignment granularity substantially harder to establish.

Public workload sources to inspect and adapt with license/provenance review:

- [NPBench](https://github.com/spcl/npbench): numerical workloads and multiple
  implementation ecosystems, useful for AI/scientific seed kernels.
- [PolyBench/C](https://www.cs.colostate.edu/~pouchet/software/polybench/polybench.html):
  loop-oriented numerical kernels useful for controlled language/compiler cases.
- [FPBench](https://github.com/FPBench/FPBench): floating-point benchmark
  infrastructure useful for accuracy-sensitive formulas and input domains.

These provide candidate workloads, not ready-made ground truth for our edit
distance. Retain source versions, licenses, modifications, and upstream links.
Add independently sourced real migration/bug-fix pairs where their provenance
and expected behavior can be verified; do not rely exclusively on mutations.

## 5. Observation Contract and Numerical Policy

The primary profile observes supported source assignment events and a terminal
output. Fix which declarations, array updates, loop controls, and helper calls
are observed. Store static site identity, dynamic occurrence, shape, dtype,
and immutable numerical snapshots. The current adapters have different coverage
limits; either select their common subset or mark a case unsupported.

Whole-array assignments and per-element loop assignments have different event
granularity. The canonical representation benchmark therefore expresses each
declared algorithmic stage as one whole-value assignment, including bundled C
`nd_array` and C++ Eigen values. A vectorized implementation and a scalar-loop
alternative must not be expected to have zero source-assignment distance solely
because their outputs agree; keep such pairs as explicit granularity challenges.
Never silently aggregate, split, or align events using hidden ground-truth
mappings.

Pre-register exact shape compatibility, scalar/vector conventions, dtype
normalization, absolute/relative tolerances, and NaN/Inf/signed-zero policy.
Choose tolerances from task requirements or independent numerical analysis,
not by increasing them until a candidate passes. Report exact and tolerance-based
agreement separately, with application-specific sensitivity curves where useful.
An arbitrary-precision reference can support output-accuracy labels, but cannot
alone certify a minimum intervention distance.

For interventions, specify the donor set, valid type/shape conversions, state
update semantics, legal target events, and whether both sides can be modified.
Use fixed costs for match, gap, and replacement. State whether output agreement
is mandatory or a residual output penalty is allowed; never compare scores
across these objectives as if they were the same distance.

Benchmark input bytes are fixed independently of a backend RNG. Include
ordinary random inputs, boundary/degenerate inputs, cancellation and wide
dynamic range, ill-conditioned inputs within the valid domain, branch-boundary
inputs, and scaling sizes. Record domain violations separately. In hardware
cases repeat identical runs to measure nondeterminism before attributing
variation to a cross-platform change.

## 6. Oracle Evidence and Leakage Prevention

Use three evidence levels rather than manufacturing a single universal oracle:

1. Certified small instances: known minimum cost under a finite, stated search
   space, with exhaustive enumeration or an independent lower-bound argument
   plus a replayed witness. State execution/loop bounds. The existing one-edit
   maximum-match search is not this oracle.
2. Constructed/annotated instances: retain changed source sites, intended
   transformation, reviewed semantic stages, and replayable feasible scripts.
   The number of injected changes is not automatically the minimum numerical
   edit count; multiple source changes may admit one downstream intervention.
3. Real-world instances: verified provenance and output expectations, with
   partial annotations and upper bounds where possible. Leave the exact minimum
   unknown when it has not been established.

Use an independent evaluator to replay a submitted script against live
executions, not just compare a returned trace file. It checks reachability,
replacement validity, original observations at edited sites, resulting traces,
and cost. The instrumented no-intervention run must also agree with an
uninstrumented run under the declared observation-preservation policy.

Ground-truth mappings, mutations, and certificates are evaluator-only data.
Split development/validation/test by kernel family (and upstream project where
applicable), keeping translations and mutations of a family in the same split.
Freeze test inputs, policies, costs, and budgets before algorithm tuning.

## 7. Metrics and Baselines

Primary metrics:

- Replay-valid script rate and invalid/unreachable intervention rate.
- Exact optimum attainment and absolute cost gap on certified instances.
- Bound gap on larger cases only when valid lower/upper bounds are available.
- Gap/match accuracy at independently certified event relations, accepting
  alternative optima. Do not invent unique ground truth for ambiguous matches.
- Recovery correctness: distinguish original agreement from agreement caused
  by intervention, and verify the unchanged/common suffix where certified.
- Backend coverage, explicit unsupported rate, execution failure, timeout, and
  resource-exhaustion rates. Publish both supported-subset and full-suite denominators.
- Wall time, number of reexecutions, peak memory, trace size, and scaling with
  trace length, array size, discrepancy count, and control-flow divergence.

Report compilation/instrumentation, original execution, intervention search,
and rendering/serialization time separately. State cold versus reused build
conditions; device synchronization and transfer costs belong in hardware reports.
Use family-level summaries and distributions rather than letting hundreds of
mutations of one kernel dominate an overall mean. Treat timeouts as censored
runs, not silently omitted samples.

Baselines should include raw tolerant LCS, a sequential/fixed-correspondence
reference-value replacement method where applicable, the current single-edit
search, and an exact bounded solver for small cases. Source/text diff and
final-output-only comparison are contextual baselines, not competitors that
claim to solve the same optimization problem. Label any locally implemented
prior-inspired baseline as such unless the original artifact is actually run.

Useful ablations: no intervention, fixed rather than searched correspondence,
single versus multiple edits, and restricted numerical policies. A source-aware
alignment baseline is legitimate but must receive only public source information,
not benchmark-private mappings. Novelty or usefulness is not established merely
by a favorable average edit count.

## 8. Case Manifest and Reproducibility

Extend the existing manifest through a versioned schema rather than changing
its current meanings in place. Each case should record:

- `family_id`, `domain`, `group`, `intended_factor`, `coupled_factors`, and
  `implementation_variant`.
- Algorithm contract, files and hashes, function interface, source provenance,
  license, and restrictions.
- Left/right language, runtime, framework, operator backend, hardware, compiler
  flags, driver versions, threading/fusion settings, and precision policy.
- Persisted input set, initial parameters/state, shapes, validity constraints,
  and repeat count.
- Observation profile, numerical policy, edit model, and resource budgets.
- Per-input original-behavior labels, oracle evidence level, witness/certificate
  locations, and whether an optimum is certified or unknown.
- Separate lifecycle and execution status: `planned`, `ready`, `missing_tool`,
  `missing_hardware`, `unsupported`, `timeout`, `failed`, or `executed`.

Keep benchmark definitions independent of NumericalDiff's current success.
An unsupported valid case remains in the catalog. Preserve raw results and
environment records; never mark a skipped or emulated environment as executed.
Use the `benchmarks/<group>/<case>` structure for human-readable cases
and an indexed manifest; the taxonomy does not require deeply nested folders.

## 9. Future coverage and acceptance criteria

Expand coverage with independently sourced migration and bug-fix pairs. Add validated
hardware runs only when the required devices are actually available. Avoid a
full cross-product of languages/frameworks/devices/precisions.

Design goals for future evaluations include the following.

1. Freeze the observation/edit contracts and implement the independent replay
   checker and certified-small-instance oracle.
2. Keep program-representation cases separate from program-logic cases. A
   language change combined with a deliberate constant change is a mixed
   challenge, not a clean member of either group.
3. Separate existing original-output labels from intervention-conditioned
   alignment labels. A `trace_equivalent` boolean alone is insufficient.
4. Add domain kernels with persisted input suites and verified no-intervention
   instrumentation fidelity; expand adapters only against explicit coverage tests.
5. Freeze family-level splits and publish the supported/unsupported coverage
   matrix before running competing methods.

Release only when every included runnable instance has reproducible inputs,
environment requirements, a fixed comparison/edit policy, and an honest oracle
evidence level. A comprehensive specification may include deferred challenges;
it must not claim they have been executed or solved.
