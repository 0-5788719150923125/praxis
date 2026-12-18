"""The operators: exact functions of the last two numbers on a position's stack.

Each takes ``head`` (the earlier number) and ``tail`` (the later one) as int64
tensors and returns the result with a mask of where it is defined. The loop
replaces both numbers with the result, except that the operators in ``UNARY`` use
the tail alone and leave the head where it is. Where a result is undefined, or at
or past ``LIMIT``, the loop leaves the stack as it was.
"""

from typing import Callable, Dict, Tuple

import torch
from torch import Tensor

# Decimal digits a number may have. 10^15 is below 2^53, so float64 holds every
# allowed value exactly.
DIGITS = 15
LIMIT = 10**DIGITS

Operator = Callable[[Tensor, Tensor], Tuple[Tensor, Tensor]]


def _always(value: Tensor) -> Tuple[Tensor, Tensor]:
    return value, torch.ones_like(value, dtype=torch.bool)


def keep(head: Tensor, tail: Tensor):
    """Leave the stack alone: how a chain shorter than the loop ends."""
    return _always(tail)


def drop(head: Tensor, tail: Tensor):
    """Throw the later number away."""
    return _always(head)


def add(head: Tensor, tail: Tensor):
    return _always(head + tail)


def subtract(head: Tensor, tail: Tensor):
    return _always(head - tail)


def multiply(head: Tensor, tail: Tensor):
    # int64 wraps silently, so the size is read in float64 first.
    return head * tail, (head.double() * tail.double()).abs() < LIMIT


def divide(head: Tensor, tail: Tensor):
    """The whole quotient, rounded down."""
    safe = torch.where(tail == 0, torch.ones_like(tail), tail)
    return torch.div(head, safe, rounding_mode="floor"), tail != 0


def remainder(head: Tensor, tail: Tensor):
    safe = torch.where(tail == 0, torch.ones_like(tail), tail)
    return torch.remainder(head, safe), tail != 0


def power(head: Tensor, tail: Tensor):
    fits = (tail >= 0) & (head.double().abs().pow(tail.double().clamp_min(0)) < LIMIT)
    # |head| <= 1 fits at any exponent; only its parity matters there.
    exponent = torch.where(tail > 64, 64 + tail % 2, tail).clamp_min(0)
    safe = torch.where(fits, head, torch.ones_like(head))
    return safe.pow(exponent), fits


def root(head: Tensor, tail: Tensor):
    """The whole square root of the later number, rounded down."""
    guess = tail.clamp_min(0).double().sqrt().long()
    guess = guess - (guess * guess > tail.clamp_min(0)).long()
    guess = guess + ((guess + 1) * (guess + 1) <= tail.clamp_min(0)).long()
    return guess, tail >= 0


def larger(head: Tensor, tail: Tensor):
    return _always(torch.maximum(head, tail))


def smaller(head: Tensor, tail: Tensor):
    return _always(torch.minimum(head, tail))


OPERATORS: Dict[str, Operator] = {
    op.__name__: op
    for op in (
        keep,
        drop,
        add,
        subtract,
        multiply,
        divide,
        remainder,
        power,
        root,
        larger,
        smaller,
    )
}
# Operators that use the later number alone and leave the earlier one in place.
UNARY = ("keep", "root")
