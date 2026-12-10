"""The hook contract between the training loop and its callbacks.

``praxis.trainers.trainer.Trainer`` calls these in list order, callbacks before
the training module's hook of the same name. Every hook receives the trainer and
the training module; the argument order matches the one Lightning used, so a
callback written against either reads the same.
"""

from typing import Any, Dict


class Callback:
    """Base class for training callbacks. Every hook is a no-op."""

    # Set by the trainer at the start of a fit; ``log`` routes through it.
    _trainer = None

    @property
    def state_key(self) -> str:
        """Key this callback's ``state_dict`` is stored under in a checkpoint."""
        return type(self).__qualname__

    def log(self, name: str, value: Any, **kwargs) -> None:
        """Record a metric with the trainer; see ``Trainer.log``."""
        if self._trainer is not None:
            self._trainer.log(name, value, **kwargs)

    def log_dict(self, metrics: Dict[str, Any], **kwargs) -> None:
        """Record several metrics with the trainer; see ``Trainer.log``."""
        if self._trainer is not None:
            self._trainer.log_dict(metrics, **kwargs)

    # ── fit ────────────────────────────────────────────────────────────────

    def on_fit_start(self, trainer, module) -> None:
        pass

    def on_fit_end(self, trainer, module) -> None:
        pass

    def teardown(self, trainer, module, stage: str) -> None:
        pass

    def on_exception(self, trainer, module, exception: BaseException) -> None:
        pass

    # ── training ───────────────────────────────────────────────────────────

    def on_train_start(self, trainer, module) -> None:
        pass

    def on_train_end(self, trainer, module) -> None:
        pass

    def on_train_epoch_start(self, trainer, module) -> None:
        pass

    def on_train_batch_start(self, trainer, module, batch, batch_idx: int) -> None:
        pass

    def on_after_backward(self, trainer, module) -> None:
        pass

    def on_before_optimizer_step(self, trainer, module, optimizer) -> None:
        pass

    def on_train_batch_end(
        self, trainer, module, outputs, batch, batch_idx: int
    ) -> None:
        pass

    # ── validation ─────────────────────────────────────────────────────────

    def on_validation_start(self, trainer, module) -> None:
        pass

    def on_validation_batch_start(
        self, trainer, module, batch, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        pass

    def on_validation_batch_end(
        self, trainer, module, outputs, batch, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        pass

    def on_validation_epoch_end(self, trainer, module) -> None:
        pass

    def on_validation_end(self, trainer, module) -> None:
        pass

    # ── checkpoints ────────────────────────────────────────────────────────

    def on_save_checkpoint(self, trainer, module, checkpoint: Dict[str, Any]) -> None:
        pass

    def on_load_checkpoint(self, trainer, module, checkpoint: Dict[str, Any]) -> None:
        pass

    def state_dict(self) -> Dict[str, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        pass
