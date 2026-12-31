# Efficient intervention search

Guided search is a proposal. The current implementation supports the two baseline methods below.

## Current baseline

The implemented methods are `lcs` and `brute_force_intervention`. The latter
stops on a fully matched baseline. Otherwise it enumerates every same-shape
assignment pair in both directions, applies exactly one value
replacement, reruns a complete program, and computes a complete tolerant LCS.
It selects the alignment by `(matches, -unmatched)`.
The method does not search combinations of interventions.

For one input, let A and B be assignment counts, n and m be trace lengths,
P be parsing/instrumentation/compilation cost, T be execution and trace collection
cost, and C be the cost of comparing two recorded arrays. If intervened trace
lengths remain comparable to the original lengths, the cost is:

`O(n*m*C + A*B*(P + T + n*m*C))`.

There are at most `2*A*B` intervention runs in addition to two original runs.
For n and m of order N and scalar values, the alignment component is O(N^4).
For altered control flow, substitute actual candidate trace lengths; arbitrary
Python execution has no finite general runtime bound. Current LCS uses O(n*m)
DP memory, in addition to stored numerical values.

## Numerical interpretation

Keep three observations distinct: equality in the original execution, equality
after an identified intervention, and unresolved differences. A restored match
is evidence about a tested counterfactual, not universal operator equivalence.

For `a=x+1` versus `a=x+2`, followed on both sides by `b=a*2; c=b-4`,
replace the right a with the left a after recording its original value.
The a event remains different; b, c, and the return match under that intervention.
The original return values can still differ.

Variable names, source text similarity, and matching line numbers never determine
cross-program pairing. Local event identifiers only locate injection sites.

## Proposed method: guided_intervention

Start with single-intervention search so its quality can be compared directly
with `brute_force_intervention`. Use the same numerical predicate and objective
for this first version; report intervention provenance separately.

1. Collect original traces and compute the original LCS once. Retain its DP table.
2. Use numerical matches as provisional anchors. Rank unmatched-block starts
   and nearby assignment pairs first. Prefer anchors that are unambiguous in the
   observed traces; repeated zeros and repeated return values are weak anchors.
3. Generate candidates lazily in expanding neighborhoods around these starts.
   Require identical shapes and favor similar relative execution positions.
   Different dtype is allowed. Do not rank mainly by small numerical distance:
   the causal difference may be large. Include both intervention directions.
4. Rerun each selected candidate with isolated inputs and fresh execution state.
   Reuse compiled instrumented code, but do not share mutable module state.
5. Score the changed trace using prefix reuse described below. Keep the best
   complete alignment and its donor, target, direction, and observed replacement.
6. Stop at a run budget in fast mode. Return `search_complete=false` if any
   candidate remains unevaluated. Exhaustive mode expands to all pairs and
   preserves the baseline candidate order for deterministic tie resolution.

Anchors, shape preferences, and windows are ordering heuristics. They are not
sound exclusion rules: a causal assignment can precede an anchor, a later use
can preserve a difference across an apparently matching event, and a shape
change can be the actual cause. Fast mode may miss the exhaustive winner.

Illustrative configuration, not currently accepted by the service:

```json
{
  "method": "guided_intervention",
  "search": {
    "mode": "budgeted",
    "max_runs": 64,
    "initial_window": 4
  }
}
```

## Reuse without guessing equivalence

Compile each instrumented module once per source revision and instrumentation
configuration. Execute the cached code in a fresh namespace on each replay.
Imported modules, RNGs, and other external state still require a deterministic
execution contract; a fresh namespace alone does not reset them.

For an injection after right event j, the recorded prefix through j is unchanged
under deterministic replay with immutable snapshots. Reuse the original LCS DP
columns for that prefix, across ALL left rows. Extend DP only for the changed
suffix. This preserves alignment freedom across the injection boundary; simply
aligning two suffixes independently would not.

If the changed right suffix has length s, scoring costs O(n*s*C), instead of
O(n*m*C). Reverse the dimensions for a left intervention. Early interventions
can still require almost the full table. Compute only scores for losing
candidates and reconstruct an alignment for the winner. Account separately for
the extra replay or stored backpointers needed for reconstruction.

Cache identical intervention executions by target, direction, input/state,
and exact effective replacement representation, including dtype and shape.
Verify exact equality on hash collisions. Tolerance-based equality must not be
used as a cache key: it is not transitive and can hide precision effects.
Sharing a replay between donors must retain their distinct provenance.

Do not claim suffix-only program execution yet. Ordinary Python frames cannot
be safely resumed from a numerical trace: aliases, live locals, loop state,
RNG state, and external side effects are missing. Initially every candidate
still executes the function from the beginning.

## Cost and guarantees

With K evaluated candidates, cached compilation, and unchanged asymptotic trace
lengths, the conservative budgeted bound is:

`O(P + T + n*m*C + K*(T + n*m*C))`.

Prefix reuse replaces each candidate's alignment term by its actual changed
suffix cost. With bounded K and scalar comparisons, alignment work is O(N^2),
but solution quality is not guaranteed. Exhaustive fallback retains the original
worst-case O(N^4) alignment cost. No universal subquadratic candidate-search
guarantee follows from arbitrary black-box numerical programs.

For A=B=100, exhaustive search attempts up to 20,000 runs. A budget of 64 allows
312.5 times fewer intervention runs. This is a run-count comparison, not a
measured wall-clock speedup or a promise of equal localization quality.

## Multiple differences: a separate extension

Use beam search over intervention histories after evaluating single-injection
search. Fix a reference direction for each search; run the reverse direction
separately. Each state contains a complete intervention history and its replayed
trace. Expand several candidate pairs, retain B best states, and limit depth to d.
With at most k expansions per state, this considers O(d*B*k) candidate replays,
rather than every combination. It can miss solutions, including ones whose
early interventions give no immediate improvement.

Recompute candidates on the current replay. Identify a target by statement ID,
dynamic occurrence, and validated execution prefix; original flat indexes can
refer to different events after a branch changes. Do not merge histories merely
because their current numeric values match. Use one consistent history for all
reported restored matches; combining independent best suffixes can be impossible.

The scoring policy must also be extended explicitly: expose residual mismatches
and intervention count, penalize extra interventions, and distinguish numerical
restoration from branch deletion or shortened traces. Single-intervention
baseline agreement and multiple-difference localization are separate metrics.

## Prerequisites and evaluation

Python tracing already copies numerical snapshots and per-run inputs. Preserve
these guarantees when adding a cache. Specify shape, NaN, tolerance direction, and target
dtype/device coercion consistently across methods. The current comparator
requires identical shapes and uses `equal_nan=False`; these choices must remain
explicit when interpreting numerical matches.

Report raw return errors separately from selected intervention-alignment errors.
Use the existing per-event alignment and intervention provenance to evaluate
localization. Aggregate booleans alone cannot establish the source of divergence.
Count failed, timed-out, and rejected interventions explicitly.

Extend benchmarks with controlled trace lengths, array sizes, early/middle/late
differences, renamed variables, inserted steps, repeated constants, multiple
independent differences, precision drift, shape changes, loops, branch changes,
and in-place mutation. Use annotated expected localizations as well as the small
exhaustive baseline; the exhaustive score winner is not semantic ground truth.

Measure replay count, comparison count, compilation count, peak memory, wall
time, agreement with the exhaustive score, localization accuracy, and unresolved
cases. Compare original exhaustive search, cached exhaustive search, budgeted
search, and budgeted search with prefix reuse. Validate promising pairings on
additional inputs without treating finite testing as an equivalence proof.

The [benchmark suite](../../benchmarks/README.md) covers execution stacks, program
representations and program logic. Guided search will need additional scaling
and localization tests. Record unavailable dependencies and hardware explicitly.
