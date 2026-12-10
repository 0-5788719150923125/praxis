"""Where the training loop meets the device topology.

The loop calls only what this object exposes, so a multi-process strategy
(``DistributedDataParallel`` under ``torchrun``) can be added without touching
the loop. Only the single-device strategy exists. A launch that asks for more
than one process fails at startup with a named error instead of silently
training on one device; ``next/lightning_removal.md`` (Section 4) describes the
distributed strategy and the rank split of the data stream it needs.
"""

import contextlib
import os

import torch


class SingleDeviceStrategy:
    """One process, one device."""

    world_size = 1
    global_rank = 0
    local_rank = 0
    node_rank = 0
    num_nodes = 1
    is_global_zero = True

    def __init__(self, device="cpu"):
        self.device = torch.device(device)

    def setup(self, module):
        """Put the module on the device; returns the module the loop trains."""
        return module.to(self.device)

    def accumulating(self, module):
        """Context for a microbatch whose gradients are not stepped yet."""
        return contextlib.nullcontext()

    def reduce(self, value):
        """Mean of ``value`` across processes."""
        return value


def resolve_strategy(device, num_nodes=1):
    """The strategy for this launch, chosen from the environment."""
    world_size = int(os.environ.get("WORLD_SIZE", "1") or 1)
    if world_size > 1 or int(num_nodes or 1) > 1:
        raise NotImplementedError(
            f"This launch asks for {max(world_size, int(num_nodes or 1))} "
            "processes (WORLD_SIZE or --num-nodes), but the training loop only "
            "has a single-device strategy. See next/lightning_removal.md, "
            "Section 4, for the distributed strategy and the data split it "
            "needs."
        )
    return SingleDeviceStrategy(device)
