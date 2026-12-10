"""Training callbacks: the hooks the training loop calls, and their registry.

``Callback`` (praxis/callbacks/base.py) is the hook contract; the loop is
``praxis.trainers.trainer.Trainer``. ``build_training_callbacks`` assembles the
ordered list for a run.
"""

from praxis import registry
from praxis.callbacks.base import Callback
from praxis.callbacks.brier_lm import BrierLMCallback
from praxis.callbacks.builder import build_training_callbacks
from praxis.callbacks.checkpoint import ModelCheckpoint
from praxis.callbacks.compute_profiler import ComputeProfilerCallback
from praxis.callbacks.dynamics import DynamicsLoggerCallback
from praxis.callbacks.engagement_live import EngagementLiveRewardCallback
from praxis.callbacks.evaluation import PeriodicEvaluation
from praxis.callbacks.generation_queue import GenerationQueueCallback
from praxis.callbacks.governor import GNSBatchGovernor
from praxis.callbacks.harmonic_weight_rl import HarmonicWeightRLCallback
from praxis.callbacks.host_memory import HostMemoryCallback
from praxis.callbacks.memory_profiler import MemoryProfilerCallback
from praxis.callbacks.metrics import MetricsLoggerCallback
from praxis.callbacks.orchestration import ExpertPoolCallback
from praxis.callbacks.paper import PaperBuildCallback
from praxis.callbacks.printing_progress import (
    PrintingProgressBar,
    create_printing_progress_bar,
)
from praxis.callbacks.progress import ProgressBar
from praxis.callbacks.rlct import RLCTLandscapeCallback
from praxis.callbacks.signal_handler import SignalHandlerCallback
from praxis.callbacks.snapshot_pump import SnapshotPumpCallback
from praxis.callbacks.spider import SpiderCallback
from praxis.callbacks.stall_watchdog import StallWatchdogCallback
from praxis.callbacks.terminal import TerminalInterface
from praxis.callbacks.vision_probe import VisionProbeCallback
from praxis.registry import Entry

registry.declare(
    "callbacks",
    entries={
        "periodic_evaluation": PeriodicEvaluation,
        "terminal_interface": TerminalInterface,
        "generation_queue": GenerationQueueCallback,
        "gns_batch_governor": GNSBatchGovernor,
        "metrics_logger": MetricsLoggerCallback,
        "dynamics_logger": DynamicsLoggerCallback,
        "rlct_landscape": RLCTLandscapeCallback,
        "vision_probe": VisionProbeCallback,
        "brier_lm": BrierLMCallback,
        "memory_profiler": MemoryProfilerCallback,
        "compute_profiler": ComputeProfilerCallback,
        "host_memory": HostMemoryCallback,
        "harmonic_weight_rl": Entry(
            HarmonicWeightRLCallback,
            (
                "Drives the harmonic-weight policy from the training loop: every "
                "``period`` steps it samples a harmonic edit to one weight row, lets "
                "training run ``horizon`` steps while integrating an EMA return from "
                "the loss improvement, then rewards the controller and keeps or rolls "
                "back the edit. Order it before ``metrics_logger``."
            ),
        ),
        "engagement_live": Entry(
            EngagementLiveRewardCallback,
            (
                "Drains live web rewards (Print answers, joke approvals) into the "
                "training loop on its own cadence, folding each interaction into the "
                "matching forward-path policy's homeostatic energy, its REINFORCE "
                "baseline. Order it before ``metrics_logger``."
            ),
        ),
        "expert_pool": Entry(
            ExpertPoolCallback,
            (
                "Drives the remote-expert pool during training: starts the Node "
                "sidecar, then each step syncs membership, runs a non-blocking local "
                "update across the pool and routes a vote through it. The pool only "
                "observes - its outputs do not feed the model's activations or loss."
            ),
        ),
        "paper_build": PaperBuildCallback,
        "spider": Entry(
            SpiderCallback,
            (
                "Mirrors the spider's ``spider.db`` counters into the metrics stream "
                "at logging intervals, so the crawl shows up as Research-tab cards. "
                "Read-only: the spider worker stays the sole writer."
            ),
        ),
        "snapshot_pump": SnapshotPumpCallback,
    },
)

__all__ = [
    "Callback",
    "ModelCheckpoint",
    "ProgressBar",
    "PrintingProgressBar",
    "SignalHandlerCallback",
    "build_training_callbacks",
    "create_printing_progress_bar",
    "PeriodicEvaluation",
    "TerminalInterface",
    "GenerationQueueCallback",
    "GNSBatchGovernor",
    "MetricsLoggerCallback",
    "DynamicsLoggerCallback",
    "RLCTLandscapeCallback",
    "VisionProbeCallback",
    "BrierLMCallback",
    "MemoryProfilerCallback",
    "ComputeProfilerCallback",
    "HostMemoryCallback",
    "StallWatchdogCallback",
    "HarmonicWeightRLCallback",
    "EngagementLiveRewardCallback",
    "ExpertPoolCallback",
    "PaperBuildCallback",
    "SpiderCallback",
    "SnapshotPumpCallback",
]
