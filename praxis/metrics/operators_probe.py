"""Does the model use its operators, and can it do arithmetic with them?

Two reads per validation, each with the operators' return switched off for
comparison (praxis/operators):

* the validation batch, in bits per token. Ordinary text holds few numbers, so a
  cost near 0 here says little;
* a fixed exam of short sums, differences and products, the same in every run.
  Bits per byte and the share of answers whose every digit is the model's first
  choice, with the earlier digits given. ``idle`` runs the exam with every pick
  forced to ``keep``: the last number still returns and nothing is computed, so
  what idling costs is the computation's own share. ``drawn`` (shown results only,
  praxis/operators/shown.py) gives each position one operator drawn at random at
  init in place of the model's read: the floor a choice has to clear.
"""

import math
import random
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.metrics.fast_weights_probe import _flagged
from praxis.metrics.source_probe import _nll_bits
from praxis.operators.loop import OperatorLoop
from praxis.operators.shown import ShownOperators

ROWS, LINES = 8, 24


@lru_cache(maxsize=1)
def exam() -> Tuple[Tuple[bytes, Tuple[Tuple[int, int], ...]], ...]:
    """Rows of ``a + b = c`` lines, and where each answer's digits lie."""
    draw = random.Random(0x0E8A)
    rows = []
    for _ in range(ROWS):
        text, answers = b"", []
        for _ in range(LINES):
            sign = draw.choice("+-*")
            top = 99 if sign == "*" else 999
            a, b = draw.randint(10, top), draw.randint(10, top)
            if sign == "-":
                a, b = max(a, b), min(a, b)
            value = {"+": a + b, "-": a - b, "*": a * b}[sign]
            text += f"{a} {sign} {b} = ".encode()
            answers.append((len(text), len(text) + len(str(value))))
            text += f"{value}\n".encode()
        rows.append((text, tuple(answers)))
    return tuple(rows)


def _sit(
    model: nn.Module, device: torch.device, offset: int
) -> Optional[Tuple[Tensor, Tensor]]:
    """Bits per answer byte, and the share of answers right."""
    rows = exam()
    length = max(len(text) for text, _ in rows)
    newline = ord("\n")
    ids = (
        torch.tensor(
            [list(text) + [newline] * (length - len(text)) for text, _ in rows],
            device=device,
        )
        + offset
    )
    labels = ids[:, 1:].contiguous()
    logits = getattr(model(input_ids=ids, labels=labels), "logits", None)
    if logits is None or logits.dim() != 3 or logits.shape[1] < length - 1:
        return None
    logits = logits[:, : length - 1].float()
    bits = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    right = logits.argmax(-1) == labels
    spent: List[Tensor] = []
    solved: List[Tensor] = []
    for b, (_, answers) in enumerate(rows):
        for start, stop in answers:  # byte i is predicted at i - 1
            spent.append(bits[b, start - 1 : stop - 1])
            solved.append(right[b, start - 1 : stop - 1].all())
    return torch.cat(spent).mean() / math.log(2.0), torch.stack(solved).float().mean()


@torch.no_grad()
def operators_costs(
    model: nn.Module, input_ids: Tensor, aligned: bool = False
) -> Dict[str, Tensor]:
    """``val_operators_swap``: bits per token lost on this batch with the return
    off. ``val_operators_exam_right``: share of the exam's answers right, and
    ``val_operators_exam_right_off`` with the return off.
    ``val_operators_exam_swap`` and ``val_operators_exam_idle``: bits per answer
    byte lost with the return off, and with every pick idle.
    ``val_operators_exam_drawn``: the same with each position's operator drawn at
    init (shown results only).

    Runs the uncompiled module. Empty when the model has no operators."""
    model = getattr(model, "_orig_mod", model)
    modules = [m for m in model.modules() if isinstance(m, OperatorLoop)]
    if not modules:
        return {}
    costs: Dict[str, Tensor] = {}
    base = _nll_bits(model, input_ids, aligned)
    if base is not None:
        with _flagged(modules, "off"):
            costs["val_operators_swap"] = _nll_bits(model, input_ids, aligned) - base
    if aligned:
        return costs
    offset = modules[0].byte_offset
    sat = _sit(model, input_ids.device, offset)
    if sat is None:
        return costs
    with _flagged(modules, "off"):
        off = _sit(model, input_ids.device, offset)
    with _flagged(modules, "idling"):
        idle = _sit(model, input_ids.device, offset)
    costs["val_operators_exam_right"] = sat[1]
    costs["val_operators_exam_right_off"] = off[1]
    costs["val_operators_exam_swap"] = off[0] - sat[0]
    costs["val_operators_exam_idle"] = idle[0] - sat[0]
    if all(isinstance(m, ShownOperators) for m in modules):
        with _flagged(modules, "drawing"):
            drawn = _sit(model, input_ids.device, offset)
        costs["val_operators_exam_drawn"] = drawn[0] - sat[0]
    return costs
