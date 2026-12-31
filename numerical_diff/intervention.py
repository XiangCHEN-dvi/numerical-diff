"""Search for a single assignment replacement and score replayed alignments."""

from __future__ import annotations

from .backends import language_for
from .instrument import run_side
from .models import CompareRequest
from .sequence_diff import AlignOp, AlignTag, alignment_equivalent, tolerant_lcs_align
from .values import InvalidIntervention, checked_cast, _preview


def _align_trace(
    req: CompareRequest,
    x: object,
    left_trace: list,
    right_trace: list,
    intervention: dict,
    search: dict,
) -> list[AlignOp]:
    base_ops = tolerant_lcs_align(left_trace, right_trace, req.rtol, req.atol)
    if req.method == "lcs" or alignment_equivalent(base_ops):
        return base_ops
    return _brute_force_intervention_align(req, x, left_trace, right_trace, base_ops, intervention, search)


def _brute_force_intervention_align(
    req: CompareRequest,
    x: object,
    left_trace: list,
    right_trace: list,
    base_ops: list[AlignOp],
    intervention: dict,
    search: dict,
) -> list[AlignOp]:
    best_ops = base_ops
    best_score = _alignment_score(base_ops)

    left_assignment_indexes = _assignment_indexes(left_trace)
    right_assignment_indexes = _assignment_indexes(right_trace)

    for left_index in left_assignment_indexes:
        for right_index in right_assignment_indexes:
            if left_trace[left_index].value.shape != right_trace[right_index].value.shape:
                search["skipped_shape"] += 2
                continue
            for side, target, donor, index, source in (
                ("right", right_trace, left_trace, right_index, left_index),
                ("left", left_trace, right_trace, left_index, right_index),
            ):
                search["attempted"] += 1
                try:
                    path = getattr(req, f"{side}_path")
                    replacement = donor[source].value
                    if language_for(path) != "python":
                        replacement = checked_cast(replacement, target[index].value.dtype)
                    changed = run_side(req, x, side, {index: replacement})
                except InvalidIntervention as exc:
                    # A valid program can reject an injected value, e.g. an invalid
                    # index or a zero denominator. Keep diagnostics for the caller.
                    search["failed"] += 1
                    search.setdefault("first_failure", f"{type(exc).__name__}: {exc}"[:300])
                    continue
                search["succeeded"] += 1
                # Relative tolerance always uses the original right-hand side as reference.
                left, right = (changed, donor) if side == "left" else (donor, changed)
                candidate = tolerant_lcs_align(left, right, req.rtol, req.atol)
                score = _alignment_score(candidate)
                if score > best_score:
                    best_ops, best_score = candidate, score
                    if not req.collect_details:
                        continue
                    actual = changed[index].injected
                    if actual is None:
                        raise RuntimeError("Missing intervention snapshot")
                    intervention.update(
                        donor_value=_preview(donor[source].value), donor_dtype=donor[source].dtype_name,
                        injected_value=_preview(actual), injected_dtype=changed[index].source_dtype or str(actual.dtype),
                        side=side, target_index=index, target_line=target[index].line,
                        donor_index=source, donor_line=donor[source].line,
                    )
    return best_ops


def _assignment_indexes(trace: list) -> list[int]:
    return [index for index, step in enumerate(trace) if step.kind == "assignment"]


def _alignment_score(ops: list[AlignOp]) -> tuple[int, int]:
    matches = sum(1 for op in ops if op.tag == AlignTag.MATCH)
    return matches, matches - len(ops)
