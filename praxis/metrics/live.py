"""Live training metrics, readable by any consumer while a run trains.

``MetricsState`` holds the rolling series and run status; ``LiveMetrics`` is the
process-wide singleton the trainers write and the terminal dashboard and web
server read, so either can run without the other.
"""

import threading
from collections import deque
from datetime import datetime
from threading import Lock


class MetricsState:
    """Manages dashboard metrics and state."""

    def __init__(self, max_data_points=1000):
        self.lock = Lock()
        self.max_data_points = max_data_points

        # Training metrics
        self.train_losses = deque(maxlen=max_data_points)
        self.val_loss = None
        self.accuracy = None
        self.fitness = None
        self.memory_churn = None

        # Progress tracking
        self.batch = 0
        self.step = 0
        self.rate = 0
        self.num_tokens = 0
        self.context_tokens = 0

        # Model info
        self.total_params = "0.00M"
        self.local_layers = 0
        self.remote_layers = 0

        # Status
        self.mode = "train"
        # Semantic training stage (preflight/pretrain/validation/...). Distinct
        # from `mode`, which is just the loop's train|validation phase.
        # Every run starts in "preflight" (compile, dataset download, encoder
        # codec pretraining); the first real training batch promotes it.
        self.stage = "preflight"
        self.status_text = "_initializing"
        self.url = "N/A"
        self.seed = None
        self.arg_hash = "000000"

        # Time tracking
        self.start_time = datetime.now()

        # Additional info
        self.info_dict = {}

        # Visual elements
        self.sign = 1

    def update_loss(self, train_loss):
        """Update training loss."""
        with self.lock:
            if train_loss is not None:
                self.train_losses.append(train_loss)

    def update_val(self, val_loss):
        """Update validation loss."""
        with self.lock:
            self.val_loss = val_loss

    def update_accuracy(self, acc0, acc1):
        """Update accuracy metrics."""
        with self.lock:
            self.accuracy = [acc0, acc1]

    def update_fitness(self, fitness):
        """Update fitness metric."""
        with self.lock:
            self.fitness = fitness

    def update_memory(self, churn):
        """Update memory churn metric."""
        with self.lock:
            self.memory_churn = churn

    def update_step(self, step):
        """Update current step."""
        with self.lock:
            self.step = step

    def update_batch(self, batch):
        """Update current batch."""
        with self.lock:
            self.batch = batch

    def update_rate(self, seconds):
        """Update processing rate."""
        with self.lock:
            self.rate = seconds

    def update_tokens(self, num_tokens):
        """Update token count."""
        with self.lock:
            self.num_tokens = num_tokens

    def update_context_tokens(self, context_tokens):
        """Update context token count."""
        with self.lock:
            self.context_tokens = context_tokens

    def update_layer_count(self, num_local, num_remote):
        """Update layer counts."""
        with self.lock:
            self.local_layers = num_local
            self.remote_layers = num_remote

    def update_url(self, url):
        """Update URL."""
        with self.lock:
            self.url = url

    def update_info(self, info_dict):
        """Update the key/value pairs to display in the info panel."""
        with self.lock:
            self.info_dict = {**self.info_dict, **info_dict}

    def update_status(self, status):
        """Update status text."""
        with self.lock:
            self.status_text = status

    def update_params(self, total_params):
        """Update total parameters."""
        with self.lock:
            self.total_params = f"{total_params / 10**6:.2f}M"

    def set_mode(self, mode):
        """Set current mode."""
        with self.lock:
            self.mode = mode

    def set_stage(self, stage):
        """Set the semantic training stage label."""
        with self.lock:
            self.stage = stage

    def set_start_time(self, time):
        """Set start time."""
        with self.lock:
            self.start_time = time

    def update_seed(self, seed):
        """Update seed."""
        with self.lock:
            self.seed = seed

    def hours_since(self):
        """Calculate hours since start."""
        current_time = datetime.now()
        time_difference = current_time - self.start_time
        hours = time_difference.total_seconds() / 3600
        return hours


def _swarm_loss_history():
    """Sampled mean expert-pool loss history, or [] when no pool is active.
    Lives behind a lazy import so non-swarm runs never touch orchestration."""
    try:
        from praxis.orchestration import status as pool_status

        return pool_status.loss_history()
    except Exception:
        return []


class LiveMetrics:
    """Singleton that holds real-time metrics independently of any dashboard."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.state = MetricsState(max_data_points=1000)
        self.status_text = "_initializing"
        self.contexts = (
            []
        )  # rolling context blocks: [{name, description, temperature, chance, text}]
        self.info_dict = {}
        self.log_lines = deque(maxlen=200)
        self._log_lock = threading.Lock()
        self._update_count = 0
        # Discrete backend events (stage transitions, milestones, ...) streamed
        # to the web app's notification bell. Each carries a monotonic id so the
        # frontend can dedupe across the repeated snapshot stream.
        self.events = deque(maxlen=100)
        self._event_seq = 0
        self._event_lock = threading.Lock()

    def add_log(self, message):
        """Add a log line."""
        with self._log_lock:
            if not message:
                return
            stripped = message.rstrip()
            lines = stripped.split("\n")
            for line in lines:
                if line.strip():
                    self.log_lines.append(line)

    def add_event(self, message, level="info"):
        """Record a discrete event for the web notification feed.

        Generic entry point: any backend code holding the LiveMetrics singleton
        can announce a milestone (stage transition, checkpoint, warning). Bumps
        the update count so the websocket emitter pushes it promptly.
        """
        if not message:
            return
        with self._event_lock:
            self._event_seq += 1
            self.events.append(
                {
                    "id": self._event_seq,
                    "message": str(message),
                    "level": level,
                    "stage": self.state.stage,
                    "hours_elapsed": self.state.hours_since(),
                }
            )
            self._update_count += 1

    def mark_updated(self):
        """Bump the update counter so the web metrics emitter pushes the next
        snapshot.

        Call after mutating display-only state (contexts, status_text, info)
        that no metric update already covers. Otherwise those changes reach the
        web Terminal only when a training step happens to bump the counter - so
        they stall during validation (no steps) until it ends, even though the
        CLI dashboard, which renders state directly, keeps showing them.
        """
        with self._event_lock:
            self._update_count += 1

    def snapshot(self):
        """Return a JSON-serializable snapshot of current metrics."""
        with self.state.lock:
            return {
                "loss": (
                    self.state.train_losses[-1] if self.state.train_losses else None
                ),
                "loss_history": list(self.state.train_losses)[-50:],
                "swarm_loss_history": _swarm_loss_history(),
                "val_loss": self.state.val_loss,
                "accuracy": self.state.accuracy,
                "fitness": self.state.fitness,
                "memory_churn": self.state.memory_churn,
                "batch": self.state.batch,
                "step": self.state.step,
                "rate": self.state.rate,
                "num_tokens": self.state.num_tokens,
                "context_tokens": self.state.context_tokens,
                "total_params": self.state.total_params,
                "local_layers": self.state.local_layers,
                "remote_layers": self.state.remote_layers,
                "mode": self.state.mode,
                "stage": self.state.stage,
                "events": list(self.events),
                "seed": self.state.seed,
                "arg_hash": self.state.arg_hash,
                "url": self.state.url,
                "hours_elapsed": self.state.hours_since(),
                "status_text": self.status_text,
                "contexts": list(self.contexts),
                "info": self.info_dict,
                "update_count": self._update_count,
                "log_lines": list(self.log_lines)[-50:],
            }
