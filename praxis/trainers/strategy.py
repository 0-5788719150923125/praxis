"""Where the training loop meets the device topology.

The loop calls only what a strategy exposes: which device it trains on, how a
training step runs, how gradients are kept local during accumulation, and the
few collectives the loop needs (stop agreement, validation means, checkpoint
data positions). ``SingleDeviceStrategy`` is one process on one device;
``DistributedStrategy`` is ``DistributedDataParallel`` over one process per
device, on one node or several.

Launching follows the old behavior: ``--device cuda`` on a host with several
GPUs trains on all of them, ``--device cuda:N`` on one. The launching process is
rank 0; at the start of the fit it re-runs the same command once per extra
local device, with the rank in the environment. ``torchrun`` works too: when
``WORLD_SIZE`` is already set, nothing is spawned. ``--num-nodes`` runs the
same launch on every node, each with its own ``--node-rank``.

The topology is fixed before anything else is built (``prepare_topology``), so
the data pipeline can split its stream by rank from the first document.
"""

import contextlib
import ctypes
import os
import signal
import socket
import subprocess
import sys
import threading
from typing import Any, List, Optional

import torch

# Set by prepare_topology when this process exported the topology itself and so
# must start the other local ranks.
_SELF_LAUNCHED = False


def global_rank() -> int:
    return int(os.environ.get("RANK", "0") or 0)


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0") or 0)


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1") or 1)


def _cuda_count() -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def _local_processes(device: str) -> int:
    """Processes this node runs: every GPU for a bare ``cuda``, else one."""
    if device == "cuda":
        return max(_cuda_count(), 1)
    return 1


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def prepare_topology(cfg) -> None:
    """Fix this process's rank and device before the run is built.

    A process started by a launcher (``torchrun``, or rank 0 below) finds its
    rank in the environment. Otherwise, when the run wants more than one
    process, this one becomes rank 0 of its node and exports the topology for
    the ranks it will start. Either way ``cfg.device`` names this rank's own
    device. A single-process run is left untouched.
    """
    global _SELF_LAUNCHED
    num_nodes = max(int(getattr(cfg, "num_nodes", 1) or 1), 1)
    if "WORLD_SIZE" not in os.environ:
        per_node = _local_processes(cfg.device)
        total = per_node * num_nodes
        if total <= 1:
            return
        node = int(getattr(cfg, "node_rank", 0) or 0)
        os.environ.update(
            {
                "WORLD_SIZE": str(total),
                "LOCAL_WORLD_SIZE": str(per_node),
                "RANK": str(node * per_node),
                "LOCAL_RANK": "0",
                "NODE_RANK": str(node),
                "MASTER_ADDR": (
                    cfg.master_addr if num_nodes > 1 else "127.0.0.1"
                ),
                "MASTER_PORT": str(
                    cfg.master_port
                    if num_nodes > 1
                    else os.environ.get("MASTER_PORT") or _free_port()
                ),
            }
        )
        _SELF_LAUNCHED = per_node > 1
    else:
        _die_with_parent()
    if world_size() <= 1:
        return
    cfg.local_rank = local_rank()
    if str(cfg.device).startswith("cuda") and _cuda_count():
        # Ranks beyond the GPU count share devices (and then talk over Gloo).
        cfg.device = f"cuda:{local_rank() % _cuda_count()}"
        torch.cuda.set_device(torch.device(cfg.device))


def _die_with_parent() -> None:
    """A rank started by rank 0 exits when rank 0 does (Linux), instead of
    waiting out a collective's timeout."""
    parent = os.environ.get("PRAXIS_PARENT_PID")
    if not parent or not sys.platform.startswith("linux"):
        return
    try:
        PR_SET_PDEATHSIG = 1
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(
            PR_SET_PDEATHSIG, signal.SIGTERM
        )
    except Exception:
        return
    if os.getppid() != int(parent):
        os._exit(1)  # rank 0 is already gone


class SingleDeviceStrategy:
    """One process, one device."""

    world_size = 1
    global_rank = 0
    local_rank = 0
    node_rank = 0
    num_nodes = 1
    is_global_zero = True
    distributed = False

    def __init__(self, device="cpu"):
        self.device = torch.device(device)

    def setup(self, module):
        """Put the module on the device; returns the module the loop trains."""
        return module.to(self.device)

    def training_step(self, module, batch, batch_idx):
        return module.training_step(batch, batch_idx)

    def accumulating(self, module):
        """Context for a microbatch whose gradients are not stepped yet."""
        return contextlib.nullcontext()

    def sync_gradients(self, params) -> None:
        """Average these parameters' gradients across processes, for a module
        that runs its own backward inside the step (``backward_in_step``)."""

    def broadcast_object(self, obj: Any) -> Any:
        """Global rank 0's ``obj``, on every process."""
        return obj

    def agree_to_stop(self, should_stop: bool, stop_signal: Optional[int]):
        return should_stop, stop_signal

    def reduce_sums(self, sums: dict, weights: dict):
        """Validation sums and weights from every process, added up."""
        return sums, weights

    def gather_object(self, obj: Any) -> List[Any]:
        return [obj]

    def teardown(self) -> None:
        pass


class _TrainingStep(torch.nn.Module):
    """Routes DDP's forward to the module's ``training_step``, so the gradients
    of whatever that step touches are synchronized."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, batch, batch_idx):
        return self.module.training_step(batch, batch_idx)


class DistributedStrategy:
    """``DistributedDataParallel``: one process per device, gradients averaged
    across processes before every optimizer step."""

    distributed = True

    def __init__(self, device, num_nodes=1):
        self.device = torch.device(device)
        self.world_size = world_size()
        self.global_rank = global_rank()
        self.local_rank = local_rank()
        self.node_rank = int(os.environ.get("NODE_RANK", "0") or 0)
        self.num_nodes = max(int(num_nodes or 1), 1)
        self.is_global_zero = self.global_rank == 0
        self._children: List[subprocess.Popen] = []
        self._ddp = None
        self._stopping = False

    # ── launch ─────────────────────────────────────────────────────────────

    def _launch_local_ranks(self) -> None:
        """Rank 0 of a self-launched node re-runs this command per extra device."""
        per_node = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        base = int(os.environ["RANK"])
        command = [sys.executable, os.path.abspath(sys.argv[0]), *sys.argv[1:]]
        for index in range(1, per_node):
            env = dict(os.environ)
            env.update(
                {
                    "RANK": str(base + index),
                    "LOCAL_RANK": str(index),
                    "PRAXIS_PARENT_PID": str(os.getpid()),
                }
            )
            self._children.append(subprocess.Popen(command, env=env))
        print(
            f"[DDP] Started {per_node - 1} more process(es); "
            f"{self.world_size} in all."
        )
        threading.Thread(target=self._watch_children, daemon=True).start()

    def _watch_children(self) -> None:
        """A rank that dies would leave the others waiting in a collective
        until it times out; end the run instead."""
        while not self._stopping:
            for rank, child in enumerate(self._children, start=1):
                code = child.poll()
                if code is not None and code != 0 and not self._stopping:
                    print(
                        f"\n[DDP] Local rank {rank} exited with code {code}; "
                        "stopping the run.",
                        flush=True,
                    )
                    self._terminate_children()
                    os._exit(code if code > 0 else 1)
            threading.Event().wait(1.0)

    def _terminate_children(self) -> None:
        for child in self._children:
            if child.poll() is None:
                child.terminate()

    # ── setup ──────────────────────────────────────────────────────────────

    def _backend(self) -> str:
        """NCCL when every local rank has a GPU of its own, else Gloo."""
        if self.device.type != "cuda":
            return "gloo"
        per_node = int(os.environ.get("LOCAL_WORLD_SIZE", self.world_size))
        return "nccl" if per_node <= _cuda_count() else "gloo"

    def setup(self, module):
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel

        if _SELF_LAUNCHED and self.local_rank == 0 and not self._children:
            self._launch_local_ranks()
        if not dist.is_initialized():
            dist.init_process_group(
                backend=self._backend(),
                rank=self.global_rank,
                world_size=self.world_size,
            )
        module = module.to(self.device)
        if getattr(module, "backward_in_step", False):
            # The step runs its own backward passes and steps, which DDP's
            # reducer cannot follow; the module syncs through sync_gradients.
            for tensor in list(module.parameters()) + list(module.buffers()):
                dist.broadcast(tensor.data, src=0)
        else:
            self._ddp = DistributedDataParallel(
                _TrainingStep(module),
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                # Branchy architectures leave parameters out of some steps.
                find_unused_parameters=True,
            )
        # Every rank starts from rank 0's weights (broadcast above);
        # from here each draws its own randomness (dropout, data workers).
        if self.global_rank:
            torch.manual_seed(torch.initial_seed() + self.global_rank)
        if self.is_global_zero:
            print(
                f"[DDP] {self.world_size} processes on {self.num_nodes} node(s), "
                f"backend {dist.get_backend()}"
            )
        return module

    # ── the step ───────────────────────────────────────────────────────────

    def training_step(self, module, batch, batch_idx):
        if self._ddp is None:
            return module.training_step(batch, batch_idx)
        return self._ddp(batch, batch_idx)

    def accumulating(self, module):
        if self._ddp is None:
            return contextlib.nullcontext()
        return self._ddp.no_sync()

    def broadcast_object(self, obj: Any) -> Any:
        import torch.distributed as dist

        box = [obj]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def sync_gradients(self, params) -> None:
        import torch.distributed as dist

        params = [p for p in params if p.requires_grad]
        # A parameter some rank left out of its step still has to join the
        # reduction on every rank, or the collectives disagree on sizes.
        has_grad = torch.tensor(
            [p.grad is not None for p in params], dtype=torch.uint8, device=self.device
        )
        dist.all_reduce(has_grad, op=dist.ReduceOp.MAX)
        grads = []
        for p, used in zip(params, has_grad.tolist()):
            if not used:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            grads.append(p.grad)
        for dtype in {g.dtype for g in grads}:
            group = [g for g in grads if g.dtype == dtype]
            flat = torch.cat([g.reshape(-1) for g in group])
            dist.all_reduce(flat)
            flat /= self.world_size
            offset = 0
            for g in group:
                g.copy_(flat[offset : offset + g.numel()].view_as(g))
                offset += g.numel()

    # ── collectives ────────────────────────────────────────────────────────

    def agree_to_stop(self, should_stop: bool, stop_signal: Optional[int]):
        """Stop together: a rank that stopped alone would leave the others
        waiting for its gradients."""
        import torch.distributed as dist

        flags = torch.tensor(
            [float(bool(should_stop)), float(stop_signal or 0)], device=self.device
        )
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        signum = int(flags[1].item())
        stop = bool(flags[0].item())
        if stop:
            self._stopping = True  # the other ranks now exit on purpose
        return stop, (signum or None)

    def reduce_sums(self, sums: dict, weights: dict):
        import torch.distributed as dist

        names = sorted(set().union(*self.gather_object(sorted(sums))))
        if not names:
            return sums, weights
        packed = torch.zeros(2, len(names), dtype=torch.float64, device=self.device)
        for i, name in enumerate(names):
            if name in sums:
                packed[0, i] = float(sums[name])
                packed[1, i] = float(weights[name])
        dist.all_reduce(packed)
        return (
            {n: packed[0, i].float().cpu() for i, n in enumerate(names)},
            {n: float(packed[1, i]) for i, n in enumerate(names)},
        )

    def gather_object(self, obj: Any) -> List[Any]:
        import torch.distributed as dist

        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, obj)
        return gathered

    def teardown(self) -> None:
        import torch.distributed as dist

        self._stopping = True
        for child in self._children:
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.terminate()
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def resolve_strategy(device, num_nodes=1):
    """The strategy for this launch, from the topology ``prepare_topology`` set."""
    if world_size() > 1:
        return DistributedStrategy(device, num_nodes)
    if int(num_nodes or 1) > 1:
        raise RuntimeError(
            "--num-nodes > 1 needs the node topology; launch through main.py "
            "(prepare_topology) or torchrun."
        )
    return SingleDeviceStrategy(device)
