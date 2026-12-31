# Trace-based numerical diff

Algorithm used by `compare_trace()` in `numerical_diff/trace_compare.py`.

## Steps

1. Generate a common master input `x` with `sample_input` using `seed + i` for zero-based sample `i`, or use the supplied
   `input_values` list (one input per sample, each matching `input_shape`). Cast
   each side to `left_dtype` / `right_dtype`, defaulting to `float64`. Configurable
   float16/float32 input precision currently requires Python targets; external
   backends accept float64. Intervention reruns use the same side-specific cast.
2. Instrument the target function in each file. After each simple assignment (`a = ...`, `x += ...`, annotated assign), record `(line, value, kind="assignment")`.
3. Record explicit return values as `(line, value, kind="return")`, so functions without assignments still produce a trace.
4. Compare trace values only when shapes are identical, using
   `abs(left - right) <= atol + rtol * abs(right)` in both intervention directions.
   Floating arithmetic is promoted to at least float64. Overflowing elements use exact squared magnitudes for the tolerance check.
   Integer pairs use exact subtraction, including Python integers beyond 64 bits.
   Mixed large integers and complex numbers use squared magnitudes with exact
   rational arithmetic for the tolerance test. Reported float64 absolute errors
   can overflow even when the relative error remains finite. NaNs never match. Infinities match only when identical.
   Match only events of the same kind: returns cannot consume assignment events
   merely because their values coincide. Names and source text are not compared.
5. Align the two trace sequences with the configured method.
   The default `brute_force_intervention` method returns immediately on a complete baseline match. Otherwise it tries each same-shape assignment pair in both directions, casts to the recipient type where supported, overwrites one side's runtime assignment value with the other side's recorded value, reruns the intervened implementation, and keeps the alignment with the most numerical matches, breaking ties by minimizing unmatched events. The optional `lcs` method uses tolerant LCS directly on recorded trace values.
6. Compute trace equivalence from the full alignment: every alignment operation must be a match.
7. Compare the original outputs. Python records only the requested invocation,
   excluding module initialization, and updates the final return event with the
   value received by the caller after cleanup and decorators.

## Result Semantics

During one comparison, Python compiles each target once per tracing mode.
The compiled code and source range are reused across samples and interventions.
Each execution creates a new module and receives a fresh input. A later comparison
reads the files again. The final return is checked after decorators and cleanup.
Its snapshot is reused only for matching numeric shape, dtype and bit pattern.

Each trace event owns a read-only NumPy snapshot. Every rerun gets its own
input. Injected snapshots have separate storage from the donor and live value.
In-place edits can affect later events in that run, but cannot change the
recorded donor or another candidate. Object arrays require recursive copying.
PyTorch snapshots copy tensor storage before NumPy conversion so the original
storage remains resizable. PyTorch and JAX interventions use the target dtype
and device placement. For PyTorch and JAX bfloat16 values the snapshot stores
float32 numbers exactly and the trace reports the source dtype. NumPy masked
arrays are rejected, including masked scalars and masks inside sequences.

For a bitwise identity intervention on a non-object array, the fresh replay
keeps its own live object. This preserves views, aliases and autograd history.
The injected snapshot remains a separate read-only copy. Changed replacements
create new objects and can break aliases. PyTorch leaf tensors retain their
gradient flag. Replacing a non-leaf tensor or an unsupported tensor or array
subclass is rejected when its semantics cannot be reconstructed.

When a mixed numerical list or tuple (including complex values) would lose integer precision in NumPy,
the snapshot retains its elements in an object array.

Python runs use the source file's own compiler flags and module metadata.
Both sides, intervention replays and benchmark runs use the same temporary
module name, `_numerical_diff_target`. The original file path remains visible.
Each invocation restores Python's random state, NumPy's legacy RNG, error
and printing settings, PyTorch's CPU RNG, already initialized CUDA RNGs,
gradient mode and default dtype, plus common JAX precision and debugging flags.
This includes first imports through `importlib` on the executing thread and
applies after an exception. The process still shares imported modules,
external files, user-created RNGs and other global state. Use trusted kernels
that do not depend on persistent mutations of that state.

Assignment and return hooks pass values through directly without adding
local variables visible to `locals()` or `vars()`. Python records the first tracing or replacement error and disables further
hooks for that invocation. The error is raised after control leaves the target
function, so its exception handlers cannot turn an instrumentation failure
into a successful result.

Comparison requires numerical assignments and returns. A non-numerical or
ragged value in an original execution stops comparison. If an intervention
introduces such a value, the search counts the failed attempt, records the
first failure and continues with the next candidate.

Replacements may round between floating precisions. A conversion that would
truncate a fractional value into an integer, wrap an integer, overflow a finite
value or drop a nonzero imaginary component is rejected. Selected interventions
include `donor_value`, `donor_dtype`, `injected_value` and `injected_dtype`.
Values are bounded previews. The assignment event retains its pre-injection value.

`equivalent` means the final return values are numerically equivalent for every checked sample.

`trace_equivalent` describes the selected alignment, including any intervention. Every assignment and return event must match. The original outputs still determine `equivalent`.

It is valid for `equivalent` to be true while `trace_equivalent` is false. That means the final outputs agree, but the implementations take different numerical paths.

## Output

The trace compare service returns structured JSON fields, not source patches:

- `equivalent`
- `trace_equivalent`
- `samples_checked`
- `output_max_abs_error` and `output_max_rel_error` aggregate original return errors.
- `max_abs_error` and `max_rel_error` aggregate selected trace errors.
- `counterexample_sample`
- `trace_divergence_sample`
- `trace_steps_left` and `trace_steps_right` count original events in the last checked sample.
- `languages` and `function_ranges` identify both source languages and function locations.
- `samples`: one entry per checked input, with its index, selected intervention
  (or null), and numerical alignment operations. Each operation contains a tag
  and optional left/right event details: source line, kind, shape, dtype, and a
  bounded textual value preview. Repeated loop events remain separate entries.

Each sample includes `original_outputs` with the two previews, equivalence,
absolute and relative errors, and the first index with the largest nonzero
absolute difference when shapes agree. A scalar index is `[]`.
The `search` object counts attempted, succeeded, failed and skipped_shape
directions. Failed conversions and target exceptions after injection reject
only that candidate. The first failure message is retained. Baseline errors,
instrumentation failures and timeouts abort the comparison. Quiet CLI runs omit sample reports.

Trace errors cover matches and pair unmatched events by occurrence within each
block, separately for assignments and returns. For paired unmatched arrays, `difference` includes the largest absolute error,
its index, both values and the zero-based partner index in `alignment`.
Extra unpaired events affect trace equivalence only. Equal
empty arrays and identical infinities contribute zero. Shape mismatches, NaNs
and mismatched infinities contribute infinite error. Relative error uses
`max(abs(right), 1e-12)` as the denominator.

The VS Code summary separates original output equivalence from selected trace
equivalence and shows the checked sample count and maximum trace errors.
The VS Code command opens a side-by-side trace view. Unmatched left events are
red and unmatched right events are green. Matches are neutral. Adjacent unmatched
events may share a display row; this does not assert a semantic pairing. When an
intervention is selected, the view names its direction and donor/target lines;
matches belong to that intervened execution, not necessarily the original run.
The view includes sample selection and difference navigation. Complete function
source is shown inline using AST source ranges, including signatures, comments,
and unexecuted branches. Context lines are neutral, not numerical matches.
Repeated loop events remain visible in execution order. Alignment is numerical,
not a source-text patch. The response includes `function_ranges` for both sides.
The tab and view titles include both filenames and the function name. Numerical
previews are collapsed by default; expanding or collapsing either side of an
aligned row synchronizes both value previews.

Non-finite error metrics are encoded as JSON strings (`"inf"`, `"-inf"`, `"nan"`)
so clients using strict JSON parsers can read the report.

The request also accepts `method`, currently `lcs` or `brute_force_intervention`.

## Alignment memory

Identical-length traces that match at every position need only a linear scan.
Otherwise the LCS pass stores one row of lengths and two bits per cell for
backtracking. For two traces of 10,000 events the direction table takes 25 MB.
Trace snapshots, alignment objects and worker memory are additional costs.
A tie still consumes the right event first during backtracking.

## Limitations

- In Python, only simple name assignments are traced, not `a[i] = ...`, object attributes, or unpacking.
- Traces follow execution order, so loops repeat lines.
- Tolerant LCS can match unrelated values if they happen to be numerically close.
- `brute_force_intervention` is intentionally expensive. For each sample it can rerun the compared functions `2 * left_assignments * right_assignments` times before selecting an alignment.
