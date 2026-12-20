"""What every kind of fast weights shares: the calls the decoder makes, and how
several kinds run beside each other."""

from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from praxis import registry

# Running-average decay of what is kept between forwards (VQ-VAE's EMA codebooks use
# 0.99).
DECAY = 0.99


class Sight(NamedTuple):
    """What each position of a batch has read, for ``T`` positions."""

    position: Tensor  # [T]
    valid: Tensor  # [B, T], bool: a real position
    same_doc: Tensor  # [B, T, T], bool
    seen: Tensor  # [B, T-1, T], bool: input j, as read by position s
    graded: Tensor  # [B, T-1], bool: s has a next input in its own document


class FastWeights(nn.Module):
    """State written during a forward pass and read later in it.

    The decoder calls ``furnish`` once when it is built. In every forward it calls
    ``begin``, then the module itself at each loop of the solve, then ``loss`` when
    training, then ``release``. A kind has to say what ``read`` adds to the block
    input and what ``get_metrics`` reports. Nothing is added while ``off`` is set, so
    the probe can price the read (praxis/metrics/fast_weights_probe.py).
    """

    def __init__(self) -> None:
        super().__init__()
        self.off = False
        # Parts a kind may build and the model looks for: vectors that outlive their
        # document and need its text, and a market for the loops of the solve.
        self.cache: Optional[nn.Module] = None
        self.effort: Optional[nn.Module] = None
        self._input: Optional[Tensor] = None
        self._valid: Optional[Tensor] = None
        self._block_ids: Optional[Tensor] = None

    def meet(self, others: Sequence["FastWeights"]) -> None:
        """The kinds that run before this one at every loop. Called before
        ``furnish``, and only beside others."""

    def furnish(
        self, layers: Iterable[nn.Module], beside: Iterable[nn.Module] = ()
    ) -> None:
        """The layers one loop of the solve runs, and what the decoder runs beside
        them."""

    def begin(
        self,
        inputs: Tensor,
        valid: Optional[Tensor] = None,
        block_ids: Optional[Tensor] = None,
    ) -> None:
        """Hold this forward's decoder input, padding and documents."""
        self._input = inputs.detach()
        shape = inputs.shape[:2]
        self._valid = valid if valid is not None and valid.shape == shape else None
        self._block_ids = (
            block_ids if block_ids is not None and block_ids.shape == shape else None
        )

    def hold_text(
        self, input_ids: Tensor, ends: Tensor, block_ids: Optional[Tensor]
    ) -> None:
        """The text under the positions, for a ``cache`` to keep."""

    def forward(self, hidden_states: Tensor) -> Tensor:
        added = self.added(hidden_states)
        return hidden_states if added is None else hidden_states + added

    def added(self, hidden_states: Tensor) -> Optional[Tensor]:
        """What this loop adds to the block input, or None outside a forward and
        while ``off``."""
        if self._input is None or self.off:
            return None
        return self.read(hidden_states)

    def read(self, hidden_states: Tensor) -> Optional[Tensor]:
        """What the kind adds at every position ``[B, T, D]``; None adds nothing."""
        raise NotImplementedError

    def sight(self, hidden_states: Tensor) -> Sight:
        """Which inputs each position has read, inside its own document."""
        if self._input.shape != hidden_states.shape:
            raise ValueError(
                "fast_weights grades each position against the decoder input one "
                "position later, so the sequence cannot change length inside the "
                f"loop (got state {tuple(hidden_states.shape)} against input "
                f"{tuple(self._input.shape)})."
            )
        batch, length, _ = hidden_states.shape
        device = hidden_states.device
        valid = self._valid
        if valid is None:
            valid = torch.ones(batch, length, dtype=torch.bool, device=device)
        valid = valid.to(device=device, dtype=torch.bool)
        docs = self._block_ids
        same_doc = (
            torch.ones(batch, length, length, dtype=torch.bool, device=device)
            if docs is None
            else docs.unsqueeze(2) == docs.unsqueeze(1)
        )
        position = torch.arange(length, device=device)
        seen = position[:-1].view(1, -1, 1) >= position.view(1, 1, -1)
        seen = seen & same_doc[:, :-1] & valid.unsqueeze(1)
        graded = (
            valid[:, :-1]
            & valid[:, 1:]
            & torch.diagonal(same_doc, offset=1, dim1=1, dim2=2)
        )
        return Sight(position, valid, same_doc, seen, graded)

    def loss(self) -> Optional[Tensor]:
        """A loss of the module's own, if it has one."""
        return None

    def release(self) -> None:
        """Drop the forward's tensors."""
        self._input = self._valid = self._block_ids = None

    def probes(self) -> List[Tuple[str, Any, str]]:
        """The validation re-runs this module can be priced by, as ``(name, part,
        flag)``: ``val_fast_weights_<name>`` is the bits lost with ``flag`` set on
        ``part``."""
        return [("swap", self, "off")]

    def get_metrics(self) -> Dict[str, float]:
        return {}


class Together(FastWeights):
    """Several kinds in one solve. At every loop each reads the same state, and what
    they add is summed. A later kind may use what an earlier one worked out
    (``meet``), so they are released last to first.

    Args:
        config: model config, handed to every kind.
        kinds: ``--fast-weights`` profiles, in order.
    """

    def __init__(self, config: Any, kinds: Sequence[str]) -> None:
        super().__init__()
        self.kinds = nn.ModuleDict(
            {kind: registry.lookup("fast_weights", kind)(config) for kind in kinds}
        )
        met: List[FastWeights] = []
        for kind in self.kinds.values():
            kind.meet(tuple(met))
            met.append(kind)
        self._borrow()

    def _borrow(self) -> None:
        """Show the model the kinds' cache and market without registering them twice."""
        for name in ("cache", "effort"):
            own = [getattr(kind, name) for kind in self.kinds.values()]
            first = next((part for part in own if part is not None), None)
            object.__setattr__(self, name, first)

    def furnish(
        self, layers: Iterable[nn.Module], beside: Iterable[nn.Module] = ()
    ) -> None:
        layers, beside = list(layers), list(beside)
        for kind in self.kinds.values():
            kind.furnish(layers, beside)
        self._borrow()

    def begin(
        self,
        inputs: Tensor,
        valid: Optional[Tensor] = None,
        block_ids: Optional[Tensor] = None,
    ) -> None:
        super().begin(inputs, valid, block_ids)
        for kind in self.kinds.values():
            kind.begin(inputs, valid, block_ids)

    def hold_text(
        self, input_ids: Tensor, ends: Tensor, block_ids: Optional[Tensor]
    ) -> None:
        for kind in self.kinds.values():
            kind.hold_text(input_ids, ends, block_ids)

    def read(self, hidden_states: Tensor) -> Optional[Tensor]:
        added = [kind.added(hidden_states) for kind in self.kinds.values()]
        added = [shift for shift in added if shift is not None]
        return sum(added[1:], added[0]) if added else None

    def loss(self) -> Optional[Tensor]:
        losses = [kind.loss() for kind in self.kinds.values()]
        losses = [loss for loss in losses if loss is not None]
        return sum(losses[1:], losses[0]) if losses else None

    def release(self) -> None:
        for kind in reversed(self.kinds.values()):
            kind.release()
        super().release()

    def get_metrics(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for kind in self.kinds.values():
            metrics.update(kind.get_metrics())
        return metrics
