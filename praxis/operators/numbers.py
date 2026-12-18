"""The numbers a position has read, taken from its own prefix.

Every position parses the bytes it has read and nothing else, so no reading can
depend on text to its right. A run of digits counts as a number once the byte
after it has been read; until then it is the number being written. ``1,234`` is
one number and ``3, 4`` is two. A comma straight after a digit leaves the question
open for up to four bytes, and the number stays unfinished until it is settled.
"""

import re
from bisect import bisect_right
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch
from torch import Tensor

from praxis.operators.table import DIGITS

# How far back a position's numbers may lie, in bytes.
REACH = 256

_DIGIT = re.compile(rb"\d")
_NUMBER = re.compile(rb"\d{1,3}(?:,\d{3})+(?![\d])|\d+")
# A number the prefix ends inside of: digits, or digits that a comma may continue.
_UNFINISHED = re.compile(rb"(?:(?<![\d,])\d{1,3}(?:,\d{3})*,\d{0,3}|\d+)\Z")


class Numbers(NamedTuple):
    """What the active positions (those that have read a number) hold."""

    index: Tensor  # [A, 2], row and position
    stack: Tensor  # [A], which of the U distinct stacks each position holds
    values: Tensor  # [U, N], a stack's whole numbers, latest first
    depth: Tensor  # [U], how many it has
    written: Tensor  # [A, DIGITS], digits of the number being written, then -1
    target: Tensor  # [A], the number the next position goes on to read, or -1


def _parse(text: bytes) -> Tuple[List[Tuple[int, int, int]], bytes]:
    """``[(start, end, value)]`` of the finished numbers, and the unfinished digits."""
    tail = _UNFINISHED.search(text)
    stop = tail.start() if tail else len(text)
    found = []
    for match in _NUMBER.finditer(text, 0, stop):
        digits = match.group().replace(b",", b"")
        # Too long to hold exactly: a number nobody can use, so it is left out.
        if len(digits.lstrip(b"0")) <= DIGITS:
            found.append((match.start(), match.end(), int(digits)))
    return found, tail.group().replace(b",", b"") if tail else b""


def read_numbers(
    input_ids: Tensor,
    ends: Tensor,
    block_ids: Optional[Tensor],
    byte_offset: int,
    count: int,
    targets: bool = False,
) -> Optional[Numbers]:
    """Parse every trunk position's prefix.

    ``ends`` [B, P] is the index of the last token each position has read. With
    ``targets`` the number that the next position's text goes on to spell is read
    too; it is for measurement and never reaches the model."""
    device = input_ids.device
    ids = (input_ids - byte_offset).tolist()
    blocks = block_ids.tolist() if block_ids is not None else None
    index, stack, written, target = [], [], [], []
    stacks: Dict[Tuple[int, ...], int] = {}
    for b, (row, row_ends) in enumerate(zip(ids, ends.tolist())):
        text = bytes(i if 0 <= i < 256 else 0 for i in row)
        if not any(48 <= c < 58 for c in text):
            continue
        starts = [0]
        if blocks is not None:
            starts += [
                i for i in range(1, len(row)) if blocks[b][i] != blocks[b][i - 1]
            ]
        spans = [(m.start(), m.end(), m.group()) for m in _NUMBER.finditer(text)]
        span_ends = [end for _, end, _ in spans]
        previous, document = -1, -1
        found: List[Tuple[int, int, int]] = []
        unfinished = b""
        for p, end in enumerate(row_ends):
            end = min(end, len(text) - 1)
            if end <= previous:  # padding repeats the last position
                continue
            opening = starts[bisect_right(starts, end) - 1]
            # Bytes without a digit change nothing once every number is finished.
            if (
                opening != document
                or unfinished
                or _DIGIT.search(text, previous + 1, end + 1)
            ):
                begin = max(opening, end + 1 - 2 * REACH)
                found, unfinished = _parse(text[begin : end + 1])
                found = [(a + begin, b + begin, value) for a, b, value in found]
                # The window may have cut the first number in two.
                if begin > opening and found and found[0][0] == begin:
                    found = found[1:]
            previous, document = end, opening
            latest = tuple(
                value for _, stop, value in found[::-1][:count] if stop > end - REACH
            )
            if not latest:
                continue
            index.append((b, p))
            stack.append(stacks.setdefault(latest, len(stacks)))
            digits = [c - 48 for c in unfinished[:DIGITS]]
            written.append(digits + [-1] * (DIGITS - len(digits)))
            goal = -1
            if targets and p + 1 < len(row_ends):
                k = bisect_right(span_ends, end + 1)
                starts_now = k < len(spans) and spans[k][0] <= row_ends[p + 1]
                # Digits already written must belong to the number being asked for.
                if starts_now and not (unfinished and spans[k][0] > end):
                    digits = spans[k][2].replace(b",", b"")
                    if len(digits.lstrip(b"0")) <= DIGITS:
                        goal = int(digits)
            target.append(goal)
    if not index:
        return None
    return Numbers(
        torch.tensor(index, device=device),
        torch.tensor(stack, device=device),
        torch.tensor(
            [[*held, *[0] * (count - len(held))] for held in stacks], device=device
        ),
        torch.tensor([len(held) for held in stacks], device=device),
        torch.tensor(written, device=device),
        torch.tensor(target, device=device),
    )
