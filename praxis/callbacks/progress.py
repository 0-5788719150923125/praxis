"""A tqdm progress bar for runs without the terminal dashboard."""

import sys
from typing import Any, Dict, Optional

from praxis.callbacks.base import Callback


def _format(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer() and abs(number) < 1e15:
        return str(int(number))
    return f"{number:.3g}"


class ProgressBar(Callback):
    """One bar for training batches, a second for each validation run.

    The postfix shows the metrics logged with ``prog_bar=True``.
    """

    def __init__(
        self, refresh_rate: int = 1, process_position: int = 0, leave: bool = False
    ):
        super().__init__()
        self.refresh_rate = max(1, int(refresh_rate))
        self.process_position = int(process_position)
        self.leave = bool(leave)
        self.train_progress_bar = None
        self.val_progress_bar = None

    def _bar(self, **kwargs):
        from tqdm.auto import tqdm

        return tqdm(
            position=self.process_position + (1 if kwargs.pop("nested", False) else 0),
            dynamic_ncols=True,
            file=sys.stdout,
            smoothing=0,
            **kwargs,
        )

    def get_metrics(self, trainer) -> Dict[str, str]:
        metrics = {"step": str(trainer.global_step)}
        for key, value in trainer.progress_bar_metrics.items():
            metrics[key] = _format(value)
        return metrics

    def on_train_start(self, trainer, module):
        if trainer.is_global_zero:
            self.train_progress_bar = self._bar(
                desc="Training",
                initial=trainer.batch_count,
                leave=self.leave,
                unit="batch",
            )

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        bar = self.train_progress_bar
        if bar is None:
            return
        bar.update(1)
        if batch_idx % self.refresh_rate == 0:
            bar.set_postfix(self.get_metrics(trainer), refresh=True)

    def on_validation_start(self, trainer, module):
        if trainer.is_global_zero:
            self.val_progress_bar = self._bar(
                desc="Validation",
                total=trainer.limit_val_batches,
                leave=False,
                nested=True,
                unit="batch",
            )

    def on_validation_batch_end(
        self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        if self.val_progress_bar is not None:
            self.val_progress_bar.update(1)

    def on_validation_end(self, trainer, module):
        self._close_val()
        if self.train_progress_bar is not None:
            self.train_progress_bar.set_postfix(self.get_metrics(trainer), refresh=True)

    def _close_val(self) -> None:
        if self.val_progress_bar is not None:
            self.val_progress_bar.close()
            self.val_progress_bar = None

    def _close(self) -> None:
        self._close_val()
        if self.train_progress_bar is not None:
            self.train_progress_bar.close()
            self.train_progress_bar = None

    def on_train_end(self, trainer, module):
        self._close()

    def on_exception(self, trainer, module, exception):
        self._close()

    def print(self, *args: Any, sep: str = " ", **kwargs: Any) -> None:
        """Print above the bars without breaking them."""
        from tqdm.auto import tqdm

        tqdm.write(sep.join(map(str, args)), file=sys.stdout)

    def active_bar(self) -> Optional[Any]:
        for bar in (self.val_progress_bar, self.train_progress_bar):
            if bar is not None and not bar.disable:
                return bar
        return None
