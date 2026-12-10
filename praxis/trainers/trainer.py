"""The training loop: plain PyTorch, counted in optimizer steps.

One ``Trainer`` drives one training module (``BackpropagationTrainer``) over an
endless stream of microbatches. It accumulates gradients over
``accumulate_grad_batches`` microbatches, steps the optimizer and the scheduler,
validates every ``val_every`` optimizer steps, and calls the callbacks in list
order at each hook (callbacks first, then the module's hook of the same name).

Two choices shape the rest:

* **The accumulation factor is read when a cycle opens.** A callback may change
  ``trainer.accumulate_grad_batches`` at any time (the batch governor does); the
  new factor takes effect at the next cycle, so every cycle is full-length and
  every microbatch loss in it is divided by the same factor.
* **A batch is fetched only when it is about to be trained.** No microbatch is
  built ahead of the hooks that run for the one before it, so data-side state a
  callback sets in ``on_train_batch_end`` applies to the very next batch.

Device topology sits behind ``praxis.trainers.strategy``; numeric precision
behind ``praxis.trainers.precision``.
"""

import contextlib
import os
from typing import Any, Dict, List, Optional

import torch

from praxis.trainers.precision import (
    convert_input,
    grad_scaler,
    resolve_precision,
    step_context,
)
from praxis.trainers.strategy import resolve_strategy


def move_to_device(batch: Any, device: torch.device) -> Any:
    """Every tensor in a (nested) batch, on ``device``."""
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=device.type == "cuda")
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)) and not hasattr(batch, "_fields"):
        return type(batch)(move_to_device(v, device) for v in batch)
    return batch


def batch_rows(batch: Any) -> Optional[int]:
    """Row count of a batch, whatever container the pipeline used."""
    if torch.is_tensor(batch):
        return int(batch.size(0)) if batch.dim() else None
    if isinstance(batch, dict):
        return batch_rows(batch.get("input_ids"))
    if isinstance(batch, (list, tuple)) and batch:
        return batch_rows(batch[0])
    return None


def _as_metric(value: Any) -> Optional[torch.Tensor]:
    """A logged value as a detached float scalar tensor, or None if it is not one."""
    if torch.is_tensor(value):
        if value.numel() != 1:
            return None
        return value.detach().reshape(()).float()
    try:
        return torch.tensor(float(value))
    except (TypeError, ValueError):
        return None


def _capture_modes(module: torch.nn.Module) -> Dict[str, bool]:
    return {name: m.training for name, m in module.named_modules()}


def _restore_modes(module: torch.nn.Module, modes: Dict[str, bool]) -> None:
    for name, m in module.named_modules():
        if name in modes:
            m.training = modes[name]


class Trainer:
    """Owns the fit: the loop, validation, logging and checkpoint state."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        precision=None,
        max_steps: Optional[int] = None,
        accumulate_grad_batches: int = 1,
        gradient_clip_val: Optional[float] = None,
        val_every: Optional[int] = None,
        limit_val_batches: Optional[int] = None,
        log_every_n_steps: int = 10,
        logger: Any = None,
        callbacks: Optional[List[Any]] = None,
        detect_anomaly: bool = False,
        benchmark: bool = True,
        num_nodes: int = 1,
    ):
        self.strategy = resolve_strategy(device, num_nodes)
        self.precision = precision or resolve_precision(None, device, verbose=False)
        self.max_steps = int(max_steps) if max_steps and max_steps > 0 else None
        self.accumulate_grad_batches = max(1, int(accumulate_grad_batches or 1))
        self.gradient_clip_val = gradient_clip_val or None
        self.val_every = int(val_every) if val_every else None
        self.limit_val_batches = limit_val_batches
        self.log_every_n_steps = max(1, int(log_every_n_steps))
        self.logger = logger
        self.callbacks = list(callbacks or [])
        self.detect_anomaly = bool(detect_anomaly)
        self.benchmark = bool(benchmark)

        # Optimizer steps taken, and microbatches trained, over the whole fit.
        self.global_step = 0
        self.batch_count = 0
        # Latest value of every logged metric; validation values are the mean
        # over the last validation run.
        self.callback_metrics: Dict[str, torch.Tensor] = {}
        self.progress_bar_metrics: Dict[str, torch.Tensor] = {}
        self.should_stop = False
        # The signal number that stopped the fit, if one did.
        self.stop_signal: Optional[int] = None
        self.training = False
        self.validating = False
        self.sanity_checking = False

        self.module = None
        self.datamodule = None
        self.optimizers: List[Any] = []
        self._accum = 1
        self.stepping = True
        self.lr_schedulers: List[Any] = []
        self.scaler = None
        self._train_loader = None
        self._train_iter = None
        self._val_loader = None
        self._pending_log: Dict[str, torch.Tensor] = {}
        self._val_sums: Dict[str, torch.Tensor] = {}
        self._val_weights: Dict[str, float] = {}
        self._val_flags: Dict[str, tuple] = {}
        self._val_batch_rows: Optional[int] = None
        # Under several processes a stop takes effect only once every rank
        # has agreed to it at a step boundary.
        self._stop_agreed = False

    # ── topology ───────────────────────────────────────────────────────────

    @property
    def device(self) -> torch.device:
        return self.strategy.device

    @property
    def is_global_zero(self) -> bool:
        return self.strategy.is_global_zero

    @property
    def global_rank(self) -> int:
        return self.strategy.global_rank

    @property
    def local_rank(self) -> int:
        return self.strategy.local_rank

    @property
    def node_rank(self) -> int:
        return self.strategy.node_rank

    @property
    def world_size(self) -> int:
        return self.strategy.world_size

    @property
    def num_nodes(self) -> int:
        return self.strategy.num_nodes

    # ── hooks ──────────────────────────────────────────────────────────────

    def _call(self, hook: str, *args) -> None:
        """Run ``hook`` on every callback in order, then on the module."""
        for callback in self.callbacks:
            getattr(callback, hook)(self, self.module, *args)
        method = getattr(self.module, hook, None)
        if callable(method):
            method(*args)

    def _call_callbacks(self, hook: str, *args) -> None:
        for callback in self.callbacks:
            getattr(callback, hook)(self, self.module, *args)

    def _keyed_callbacks(self):
        """``(state key, callback)`` pairs; repeated classes get ``#n`` suffixes."""
        seen: Dict[str, int] = {}
        for callback in self.callbacks:
            key = getattr(callback, "state_key", type(callback).__qualname__)
            n = seen.get(key, 0)
            seen[key] = n + 1
            yield (key if n == 0 else f"{key}#{n}"), callback

    # ── logging ────────────────────────────────────────────────────────────

    def log(
        self,
        name: str,
        value: Any,
        *,
        on_step: Optional[bool] = None,
        on_epoch: Optional[bool] = None,
        logger: bool = True,
        batch_size: Optional[int] = None,
        prog_bar: bool = False,
        **_ignored,
    ) -> None:
        """Record one metric.

        During validation a value is averaged over the run, weighted by
        ``batch_size`` (the current batch's rows when not given), and published
        when the run ends. Anywhere else it replaces the previous value at once.
        ``on_step`` and ``on_epoch`` keep their usual meaning: ``on_epoch=False``
        during validation publishes at once, ``on_epoch=True`` outside it is a
        plain value, since this loop has no epochs.
        """
        metric = _as_metric(value)
        if metric is None:
            return
        averaged = self.validating and (on_epoch if on_epoch is not None else True)
        if averaged:
            weight = batch_size if batch_size else (self._val_batch_rows or 1)
            weight = float(weight)
            if name in self._val_sums:
                self._val_sums[name] = self._val_sums[name] + metric * weight
                self._val_weights[name] += weight
            else:
                self._val_sums[name] = metric * weight
                self._val_weights[name] = weight
            self._val_flags[name] = (logger, prog_bar)
            return
        self.callback_metrics[name] = metric
        if prog_bar:
            self.progress_bar_metrics[name] = metric
        if logger:
            self._pending_log[name] = metric

    def log_dict(self, metrics: Dict[str, Any], **kwargs) -> None:
        for name, value in metrics.items():
            self.log(name, value, **kwargs)

    def _publish_validation(self) -> Dict[str, torch.Tensor]:
        """Write the validation means into ``callback_metrics``; returns the
        ones logged for the logger."""
        logged = {}
        for name, total in self._val_sums.items():
            weight = self._val_weights.get(name) or 1.0
            mean = total / weight
            self.callback_metrics[name] = mean
            to_logger, to_bar = self._val_flags.get(name, (True, False))
            if to_bar:
                self.progress_bar_metrics[name] = mean
            if to_logger:
                logged[name] = mean
        return logged

    def _flush_logger(self) -> None:
        if self.logger is None or not self._pending_log or not self.is_global_zero:
            self._pending_log = {}
            return
        metrics = {k: float(v) for k, v in self._pending_log.items()}
        self._pending_log = {}
        self.logger.log_metrics(metrics, step=self.global_step)

    # ── fit ────────────────────────────────────────────────────────────────

    def fit(self, module, datamodule=None, ckpt_path: Optional[str] = None) -> None:
        """Train ``module`` on ``datamodule``'s stream, resuming from ``ckpt_path``."""
        self.module = module
        module.trainer = self
        for callback in self.callbacks:
            callback._trainer = self
        self.datamodule = datamodule
        optimizer, scheduler = module.configure_optimizers()
        self.optimizers = [optimizer]
        self.lr_schedulers = [scheduler] if scheduler is not None else []
        self.scaler = grad_scaler(self.precision, self.device)
        torch.backends.cudnn.benchmark = self.benchmark

        anomaly = (
            torch.autograd.set_detect_anomaly(True)
            if self.detect_anomaly
            else contextlib.nullcontext()
        )
        try:
            with anomaly:
                checkpoint = self._load(ckpt_path) if ckpt_path else None
                self.strategy.setup(module)
                if checkpoint is not None:
                    self._restore_modules_and_callbacks(checkpoint)
                self._call("on_fit_start")
                if self.logger is not None and self.is_global_zero:
                    log_hyperparams = getattr(self.logger, "log_hyperparams", None)
                    if callable(log_hyperparams):
                        log_hyperparams(dict(getattr(module, "hparams", {}) or {}))
                if checkpoint is not None:
                    self._restore_training_state(checkpoint)
                    print(
                        f"[Checkpoint] Resumed at step {self.global_step} "
                        f"(batch {self.batch_count}) from {ckpt_path}"
                    )
                del checkpoint
                self._run_training()
        except BaseException as exception:
            self._call_callbacks("on_exception", exception)
            self._finalize_logger("failed")
            self._release_loaders()
            self._teardown_hooks()
            self.strategy.teardown()
            raise
        self._release_loaders()
        self._call("on_fit_end")
        self._finalize_logger("success")
        self._teardown_hooks()
        self.strategy.teardown()

    def _finalize_logger(self, status: str) -> None:
        finalize = getattr(self.logger, "finalize", None)
        if callable(finalize):
            try:
                finalize(status)
            except Exception as e:
                print(f"[Warning] Logger finalize failed: {e}")

    def _teardown_hooks(self) -> None:
        for callback in self.callbacks:
            try:
                callback.teardown(self, self.module, "fit")
            except Exception as e:
                print(f"[Warning] {type(callback).__name__}.teardown failed: {e}")

    def _release_loaders(self) -> None:
        self._train_iter = None
        self._train_loader = None
        self._val_loader = None

    def _stopping(self) -> bool:
        """Whether the fit stops: at once on one process, by agreement on several."""
        if self.strategy.distributed:
            return self._stop_agreed
        return self.should_stop

    def _agree_to_stop(self) -> None:
        """Settle ``should_stop`` across processes at a step boundary."""
        if not self.strategy.distributed:
            return
        stop, signum = self.strategy.agree_to_stop(self.should_stop, self.stop_signal)
        if stop:
            self.should_stop = self._stop_agreed = True
            if self.stop_signal is None:
                self.stop_signal = signum

    def _done(self) -> bool:
        if self._stopping():
            return True
        return self.max_steps is not None and self.global_step >= self.max_steps

    def _prepare(self, batch: Any) -> Any:
        return move_to_device(convert_input(batch, self.precision), self.device)

    def _run_training(self) -> None:
        module = self.module
        optimizer = self.optimizers[0]
        scheduler = self.lr_schedulers[0] if self.lr_schedulers else None

        self.training = True
        self._call("on_train_start")
        self._call("on_train_epoch_start")

        loader = self.datamodule.train_dataloader()
        self._train_loader = loader
        self._train_iter = iter(loader)
        produced = False  # whether the current pass over the loader yielded a batch
        micro = 0
        accum = self.accumulate_grad_batches

        while not self._done():
            try:
                batch = next(self._train_iter)
            except StopIteration:
                if not produced:
                    print("[TRAIN] The training stream yielded no batches; stopping.")
                    break
                # A finite stream: start another pass, as an epoch would.
                produced = False
                self._train_iter = iter(loader)
                self._call("on_train_epoch_start")
                continue
            produced = True

            batch_idx = self.batch_count
            batch = self._prepare(batch)
            self._call("on_train_batch_start", batch, batch_idx)
            if self.should_stop and not self.strategy.distributed:
                break

            if micro == 0:
                accum = max(1, int(self.accumulate_grad_batches))
                self._accum = accum
                optimizer.zero_grad(set_to_none=True)
            stepping = micro + 1 >= accum
            # Read by a module that steps parts of itself inside the step.
            self.stepping = stepping

            sync = (
                contextlib.nullcontext()
                if stepping
                else self.strategy.accumulating(module)
            )
            with sync:
                with step_context(self.precision, self.device):
                    loss = self.strategy.training_step(module, batch, batch_idx)
                if loss is not None and not getattr(module, "backward_in_step", False):
                    self.backward(loss)
            self._call("on_after_backward")
            micro += 1

            if stepping:
                self._optimizer_step(optimizer, scheduler)
                micro = 0

            self.batch_count += 1
            outputs = {"loss": loss.detach()} if torch.is_tensor(loss) else None
            self._call("on_train_batch_end", outputs, batch, batch_idx)

            if stepping:
                self._agree_to_stop()
                if self.global_step % self.log_every_n_steps == 0:
                    self._flush_logger()
                if (
                    self.val_every
                    and self.global_step % self.val_every == 0
                    and not self._stopping()
                ):
                    self._validate()

        self._call("on_train_end")
        self.training = False

    def backward(self, loss: torch.Tensor) -> None:
        """Backpropagate one microbatch's loss, scaled for accumulation and mixed
        precision. A module with ``backward_in_step`` calls this from its own
        training step, once per loss, and returns a detached loss."""
        scaled = loss / self._accum
        if self.scaler is not None:
            scaled = self.scaler.scale(scaled)
        scaled.backward()

    def sync_gradients(self, params) -> None:
        """Average these gradients across processes. A ``backward_in_step``
        module calls this before stepping any optimizer of its own; the loop
        does not sync such a module, and DDP does not wrap it."""
        self.strategy.sync_gradients(params)

    def _optimizer_step(self, optimizer, scheduler) -> None:
        """Unscale (fp16), hooks, clip, step: callbacks see unclipped gradients."""
        if self.scaler is not None:
            self.scaler.unscale_(optimizer)
        self._call("on_before_optimizer_step", optimizer)
        if self.gradient_clip_val:
            torch.nn.utils.clip_grad_norm_(
                self._optimizer_params(optimizer), self.gradient_clip_val
            )
        if self.scaler is not None:
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()
        self.global_step += 1
        if scheduler is not None:
            scheduler.step()

    def _optimizer_params(self, optimizer) -> List[torch.Tensor]:
        groups = getattr(optimizer, "param_groups", None)
        if groups:
            return [p for group in groups for p in group["params"]]
        return [p for p in self.module.parameters() if p.requires_grad]

    # ── validation ─────────────────────────────────────────────────────────

    def _validation_loader(self):
        """The validation loader, built once; None when there is none.

        Never truth-tested: a loader over an ``IterableDataset`` has no length.
        """
        if self._val_loader is None:
            loader = self.datamodule.val_dataloader() if self.datamodule else None
            empty = loader is None or (isinstance(loader, (list, tuple)) and not loader)
            self._val_loader = False if empty else loader
        return None if self._val_loader is False else self._val_loader

    def _validate(self) -> None:
        loader = self._validation_loader()
        if loader is None:
            return
        module = self.module
        # Gradients are spent at a step boundary; free them for the run.
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)

        self.training = False
        self.validating = True
        self._val_sums, self._val_weights, self._val_flags = {}, {}, {}
        modes = _capture_modes(module)
        # Each process validates its own share of the stream.
        limit = self.limit_val_batches
        if limit is not None:
            limit = -(-int(limit) // self.world_size)
        try:
            with torch.inference_mode():
                module.eval()
                self._call("on_validation_start")
                for batch_idx, batch in enumerate(loader):
                    if self.should_stop:
                        break
                    if limit is not None and batch_idx >= limit:
                        break
                    batch = self._prepare(batch)
                    self._val_batch_rows = batch_rows(batch)
                    self._call("on_validation_batch_start", batch, batch_idx)
                    with step_context(self.precision, self.device):
                        outputs = module.validation_step(batch, batch_idx)
                    self._call("on_validation_batch_end", outputs, batch, batch_idx)
                self._val_sums, self._val_weights = self.strategy.reduce_sums(
                    self._val_sums, self._val_weights
                )
                self._publish_validation()
                self._call("on_validation_epoch_end")
                logged = self._publish_validation()
                if logged and self.logger is not None and self.is_global_zero:
                    self.logger.log_metrics(
                        {k: float(v) for k, v in logged.items()},
                        step=self.global_step,
                    )
                self._call("on_validation_end")
        finally:
            _restore_modes(module, modes)
            self._val_batch_rows = None
            self.validating = False
            self.training = True

    # ── checkpoints ────────────────────────────────────────────────────────

    def dump_checkpoint(self, data_states: Optional[List[Any]] = None) -> Dict[str, Any]:
        """Everything a resume needs, as one dict.

        ``data_states`` holds every process's data position, by global rank;
        without it, this process's own.
        """
        module = self.module
        checkpoint: Dict[str, Any] = {
            "global_step": self.global_step,
            "batch_count": self.batch_count,
            "state_dict": module.state_dict(),
            "hyper_parameters": dict(getattr(module, "hparams", {}) or {}),
            "optimizer": self.optimizers[0].state_dict() if self.optimizers else None,
            "scheduler": (
                self.lr_schedulers[0].state_dict() if self.lr_schedulers else None
            ),
            "callbacks": {},
        }
        if self.scaler is not None:
            checkpoint["scaler"] = self.scaler.state_dict()
        for key, callback in self._keyed_callbacks():
            state = callback.state_dict()
            if state:
                checkpoint["callbacks"][key] = state
        if data_states is None:
            data_states = [self._data_state()]
        if any(state is not None for state in data_states):
            checkpoint["datamodule_states"] = data_states
        self._call_callbacks("on_save_checkpoint", checkpoint)
        on_save = getattr(module, "on_save_checkpoint", None)
        if callable(on_save):
            on_save(checkpoint)
        return checkpoint

    def _data_state(self) -> Any:
        state_dict = getattr(self.datamodule, "state_dict", None)
        return state_dict() if callable(state_dict) else None

    def save_checkpoint(self, filepath: str) -> None:
        """Write the checkpoint to ``filepath``, atomically, on rank zero.

        Every process must call it: each contributes its data position.
        """
        data_states = self.strategy.gather_object(self._data_state())
        if not self.is_global_zero:
            return
        checkpoint = self.dump_checkpoint(data_states)
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        partial = f"{filepath}.partial"
        torch.save(checkpoint, partial)
        os.replace(partial, filepath)

    @staticmethod
    def _load(ckpt_path: str) -> Dict[str, Any]:
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)

    def _restore_modules_and_callbacks(self, checkpoint: Dict[str, Any]) -> None:
        module = self.module
        on_load = getattr(module, "on_load_checkpoint", None)
        if callable(on_load):
            on_load(checkpoint)
        module.load_state_dict(
            checkpoint["state_dict"], strict=getattr(module, "strict_loading", True)
        )
        states = checkpoint.get("datamodule_states") or []
        load_state = getattr(self.datamodule, "load_state_dict", None)
        if states and callable(load_state):
            if len(states) == self.world_size:
                if states[self.global_rank] is not None:
                    load_state(states[self.global_rank])
                    if self.is_global_zero:
                        print("[Checkpoint] Restored dataset positions")
            elif self.is_global_zero:
                # Each process reads its own slice of the stream, so positions
                # saved under another process count do not carry over.
                print(
                    f"[Checkpoint] Saved with {len(states)} process(es), resumed "
                    f"with {self.world_size}: dataset streams start fresh."
                )
        self._call_callbacks("on_load_checkpoint", checkpoint)
        states = checkpoint.get("callbacks") or {}
        for key, callback in self._keyed_callbacks():
            if key in states:
                callback.load_state_dict(states[key])

    def _restore_training_state(self, checkpoint: Dict[str, Any]) -> None:
        self.global_step = int(checkpoint.get("global_step", 0))
        self.batch_count = int(checkpoint.get("batch_count", 0))
        if self.optimizers and checkpoint.get("optimizer") is not None:
            self.optimizers[0].load_state_dict(checkpoint["optimizer"])
        if self.lr_schedulers and checkpoint.get("scheduler") is not None:
            self.lr_schedulers[0].load_state_dict(checkpoint["scheduler"])
        if self.scaler is not None and checkpoint.get("scaler") is not None:
            self.scaler.load_state_dict(checkpoint["scaler"])
