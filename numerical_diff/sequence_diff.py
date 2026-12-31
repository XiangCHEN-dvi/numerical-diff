from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum

from .metrics import _array_error, values_close
from .models import TraceStep


class AlignTag(str, Enum):
    MATCH = "match"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class AlignOp:
    tag: AlignTag
    left: TraceStep | None
    right: TraceStep | None


def tolerant_lcs_align(
    left: list[TraceStep],
    right: list[TraceStep],
    rtol: float,
    atol: float,
) -> list[AlignOp]:
    n, m = len(left), len(right)

    def matches(a, b):
        return a.kind == b.kind and values_close(a.value, b.value, rtol, atol)

    if n == m and all(matches(a, b) for a, b in zip(left, right)):
        return [AlignOp(AlignTag.MATCH, a, b) for a, b in zip(left, right)]

    # One rolling row of lengths and two bits per traceback direction.
    # Prefer RIGHT on ties to preserve the original alignment.
    diagonal, take_right, take_left = 0, 1, 2
    directions = bytearray((n * m + 3) // 4)
    lengths = [0] * (m + 1)
    for i, a in enumerate(left):
        previous = 0
        for j, b in enumerate(right, 1):
            above = lengths[j]
            if matches(a, b):
                lengths[j] = previous + 1
                direction = diagonal
            elif lengths[j - 1] >= above:
                lengths[j] = lengths[j - 1]
                direction = take_right
            else:
                direction = take_left
            previous = above
            cell = i * m + j - 1
            directions[cell >> 2] |= direction << (2 * (cell & 3))

    ops: list[AlignOp] = []
    i, j = n, m
    while i and j:
        cell = (i - 1) * m + j - 1
        direction = (directions[cell >> 2] >> (2 * (cell & 3))) & 3
        if direction == diagonal:
            ops.append(AlignOp(AlignTag.MATCH, left[i - 1], right[j - 1]))
            i -= 1
            j -= 1
        elif direction == take_right:
            ops.append(AlignOp(AlignTag.RIGHT, None, right[j - 1]))
            j -= 1
        else:
            ops.append(AlignOp(AlignTag.LEFT, left[i - 1], None))
            i -= 1
    ops.extend(AlignOp(AlignTag.LEFT, left[k], None) for k in range(i - 1, -1, -1))
    ops.extend(AlignOp(AlignTag.RIGHT, None, right[k]) for k in range(j - 1, -1, -1))
    ops.reverse()
    return ops


def alignment_equivalent(ops: list[AlignOp]) -> bool:
    return all(op.tag == AlignTag.MATCH for op in ops)


def _paired_events(ops: list[AlignOp]):
    """Pair gaps in occurrence order within each event kind and match boundary."""
    pending = defaultdict(lambda: (deque(), deque()))
    for i, op in enumerate(ops):
        if op.tag == AlignTag.MATCH:
            pending.clear()
            yield i, i
        else:
            side = 0 if op.left is not None else 1
            event = op.left if side == 0 else op.right
            queues = pending[event.kind]
            queues[side].append(i)
            if queues[1 - side]:
                yield queues[0].popleft(), queues[1].popleft()


def max_alignment_error(ops: list[AlignOp], details=None) -> tuple[float, float]:
    max_abs = max_rel = 0.0
    for i, j in _paired_events(ops):
        left, right = ops[i].left.value, ops[j].right.value
        worst = {} if details is not None and i != j and left.ndim else None
        absolute, relative = _array_error(left, right, worst)
        if worst:
            for index, side in ((i, "left"), (j, "right")):
                details[index][side]["difference"] = {
                    **worst, "max_abs_error": absolute, "paired_event": j if side == "left" else i,
                }
        max_abs = max(max_abs, absolute)
        max_rel = max(max_rel, relative)
    return max_abs, max_rel
