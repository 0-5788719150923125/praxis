from typing import Any, Callable, Dict, Optional, TypeVar

import torch.nn as nn
from torch import Tensor

ConfigType = TypeVar("ConfigType", bound="AutoConfig")


class BaseHalting(nn.Module):
    """No-op halting strategy. Always runs full depth, never halts early."""

    # Whether every loop computes the same function, so a block must see one
    # depth index per position in the loop rather than one per step taken.
    FOLDS_DEPTH: bool = False

    def __init__(self, config: ConfigType) -> None:
        super().__init__()
        self.num_layers = getattr(config, "num_layers", config.depth)
        self.depth = config.depth
        # When False, subclasses must not fold this forward into their reported
        # distributions. The model clears it while an encoder is in its codec
        # pretraining ("preflight") stage, where the decoder runs but its loop
        # count is not yet a meaningful early-exit signal.
        self.record_metrics = True

    def get_depth(self) -> int:
        """Return the effective depth for this forward pass."""
        return self.depth

    def seed(self, hidden_states: Tensor) -> None:
        """Capture a baseline from the pre-loop hidden states."""
        pass

    def mask(self, valid: Optional[Tensor]) -> None:
        """Mark this forward's real positions, ``[B, T]`` (False = padding)."""
        pass

    def initial_state(self, hidden_states: Tensor) -> Tensor:
        """The loop's starting state, given the decoder input."""
        return hidden_states

    def block_depth(self, current_depth: int) -> int:
        """The depth index the block computes at, for the step at ``current_depth``."""
        return current_depth

    def inject(self, hidden_states: Tensor, current_depth: int) -> Tensor:
        """The block input for one loop step, given the current state."""
        return hidden_states

    def settle(self, hidden_states: Tensor) -> Tensor:
        """The state after one loop step, given the block output."""
        return hidden_states

    def check(self, hidden_states: Tensor, current_depth: int) -> bool:
        """Check whether the decoder should halt early."""
        return False

    def wants_probe(self) -> bool:
        """Whether to re-run the loop after this forward, through ``probe``."""
        return False

    def probe(
        self,
        hidden_states: Tensor,
        step: Callable[[Tensor], Tensor],
        restart: Optional[Callable[[], None]] = None,
    ) -> None:
        """Read the loop again from a start of its own; ``step`` runs one loop.
        ``restart`` clears state the loop keeps outside this module (the K/V
        source bank, the activations' previous loop) before a solve that starts
        over."""
        pass

    def release(self) -> None:
        """Drop anything held for the loop, once the loop has finished."""
        pass

    def get_metrics(self) -> Dict[str, Any]:
        return {}
