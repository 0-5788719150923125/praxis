"""Where does a run's code land between local and distributed?

The scaling conjecture (research paper, Section "The Scaling Conjecture") says a
model trained on a consensus objective lands nearer a LOCAL code - roughly one
unit of capacity per pattern - and a fixed harmonic basis nearer a DISTRIBUTED
one. The counting half is proved for any distributed code; where training lands
is the measurable half, and it needs a read that every run has, with or without
a harmonic field, so runs of both kinds can sit on one chart.

THE BASIS. Local versus distributed is a statement about units, so it needs a
basis the units privilege. A feedforward layer's hidden units have one: the
elementwise nonlinearity acts on each unit alone, so rotating them changes the
function. The residual stream has no such basis, and only basis-free reads are
taken there. The feedforward read is the input to each ``ffn`` module's last
linear layer (the post-activation hidden), taken on the module's last call, so a
recurrent or equilibrium loop is read at the state it ended on.

THE INPUT-DEPENDENT PART. Each unit's mean over the sample is removed first.
The mean is what every input shares - the consensus - and a unit holding a large
constant would otherwise read as "carrying" every input.

THE READS, each a fraction in [0, 1] so runs of different widths compare:

    val_code_population    mean over inputs of the participation ratio across
                           units, over the width: how much of the layer each
                           input occupies. One-hot (a local code) gives 1/width;
                           an unstructured Gaussian code gives about 1/3.
    val_code_lifetime      mean over units of the participation ratio across
                           inputs, over the sample size: how many of the inputs
                           each unit serves. Same reference values.
    val_code_rank          effective rank of the feedforward code, over the
                           width: how many directions its variance spreads over.
    val_code_readout_rank  the same for the classifier's input, a basis-free read
                           every model with a classifier has.

The participation ratio of a vector ``v`` is ``(sum v^2)^2 / sum v^4``; of a
covariance, ``(tr C)^2 / tr(C^2)``. The rank's ``tr(C^2)`` is corrected for the
finite sample (``- (tr C)^2 / n``), so a wide layer read on few rows is not
mistaken for a low-rank one.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

# Rows (positions) read per batch: enough for a stable rank at the widths
# Praxis builds, cheap enough to run on every validation probe batch.
MAX_ROWS = 4096
_EPS = 1e-12


def _rows(hidden: Tensor) -> Optional[Tensor]:
    """``[..., U]`` to a centered float ``[n, U]``, strided down to MAX_ROWS."""
    if hidden.dim() < 2:
        return None
    rows = hidden.detach().reshape(-1, hidden.size(-1)).float()
    rows = rows[torch.isfinite(rows).all(dim=-1)]
    if rows.size(0) > MAX_ROWS:
        stride = rows.size(0) // MAX_ROWS
        rows = rows[::stride][:MAX_ROWS]
    if rows.size(0) < 2:
        return None
    return rows - rows.mean(dim=0, keepdim=True)


def _participation(energy: Tensor, dim: int) -> Tensor:
    """Participation ratio of ``energy`` (squared values) along ``dim``, over
    that dimension's size. Zero where there is no energy at all."""
    total = energy.sum(dim=dim)
    peak = energy.pow(2).sum(dim=dim)
    return torch.where(
        peak > _EPS, total.pow(2) / peak.clamp_min(_EPS), torch.zeros_like(total)
    ) / energy.size(dim)


def effective_rank(rows: Tensor) -> Optional[float]:
    """Finite-sample-corrected effective rank of centered ``[n, U]`` rows,
    over ``U``."""
    n, width = rows.shape
    cov = rows.T @ rows / n if width <= n else rows @ rows.T / n
    trace = cov.diagonal().sum()
    if trace <= _EPS:
        return None
    square = cov.pow(2).sum() - trace.pow(2) / n
    square = square.clamp_min(trace.pow(2) / width)
    return float((trace.pow(2) / square / width).clamp(max=1.0))


def code_shape(hidden: Tensor) -> Optional[Dict[str, float]]:
    """Population density, lifetime density and effective rank of one code."""
    rows = _rows(hidden)
    if rows is None:
        return None
    rank = effective_rank(rows)
    if rank is None:
        return None
    energy = rows.pow(2)
    return {
        "population": float(_participation(energy, dim=1).mean()),
        "lifetime": float(_participation(energy, dim=0).mean()),
        "rank": rank,
    }


def _last_linear(module: nn.Module) -> Optional[nn.Linear]:
    linears = [m for m in module.modules() if isinstance(m, nn.Linear)]
    return linears[-1] if linears else None


@torch.no_grad()
def code_probe(
    model: nn.Module, input_ids: Tensor, aligned: bool = False
) -> Dict[str, float]:
    """The code-shape reads for one batch, keyed as logged (``val_code_*``).

    Runs the uncompiled module, so the probe never spends the compiled model's
    recompile budget. Reads it cannot take are left out: a model with no
    feedforward linear (PEER, KAN) has no ``population``/``lifetime``/``rank``,
    and one with no classifier has no ``readout_rank``.
    """
    model = getattr(model, "_orig_mod", model)
    root = getattr(model, "decoder", None)
    root = model if root is None else root
    captured: Dict[str, Tensor] = {}
    handles = []

    def keep(name):
        def hook(_module, args, kwargs):
            source = args[0] if args else next(iter(kwargs.values()), None)
            if torch.is_tensor(source):
                captured[name] = source

        return hook

    for name, module in root.named_modules():
        if name.split(".")[-1] == "ffn":
            linear = _last_linear(module)
            if linear is not None:
                handles.append(
                    linear.register_forward_pre_hook(
                        keep(f"ffn:{name}"), with_kwargs=True
                    )
                )
    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, nn.Module):
        handles.append(
            classifier.register_forward_pre_hook(keep("readout"), with_kwargs=True)
        )
    if not handles:
        return {}

    labels = input_ids if aligned else input_ids[:, 1:].contiguous()
    try:
        model(input_ids=input_ids, labels=labels)
    finally:
        for handle in handles:
            handle.remove()

    stats: Dict[str, float] = {}
    shapes: List[Dict[str, float]] = [
        shape
        for key, hidden in captured.items()
        if key.startswith("ffn:") and (shape := code_shape(hidden)) is not None
    ]
    if shapes:
        for read in ("population", "lifetime", "rank"):
            stats[f"val_code_{read}"] = sum(s[read] for s in shapes) / len(shapes)
    if "readout" in captured:
        rows = _rows(captured["readout"])
        rank = effective_rank(rows) if rows is not None else None
        if rank is not None:
            stats["val_code_readout_rank"] = rank
    return stats
