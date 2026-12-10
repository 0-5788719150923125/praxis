"""Callback: the image-gain probe (praxis/metrics/image_probe.py).

Every ``period`` optimizer steps, on the training thread, it re-scores the
batch in hand with its images swapped between documents and stashes the
reading on the vision module, whose ``training_metrics()`` hands it to the
Dynamics tab. The two forwards run without gradients, in training mode.
"""

from praxis.callbacks.base import Callback
from praxis.metrics.image_probe import image_swap_gain


class VisionProbeCallback(Callback):
    """Measure whether the model's answers depend on their own images."""

    def __init__(self, period: int = 10):
        super().__init__()
        self.period = int(period)
        self._last_step = -1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if self._last_step >= 0 and step - self._last_step < self.period:
            return
        if not isinstance(batch, dict) or batch.get("images") is None:
            return
        model = getattr(pl_module, "model", pl_module)
        core = getattr(model, "_orig_mod", model)
        vision = getattr(core, "vision", None)
        if vision is None:
            return
        self._last_step = step
        try:
            fields, skip = pl_module._handle_batch_format(
                batch, batch_idx, is_training=True
            )
            if skip or fields is None:
                return
            gain = image_swap_gain(core, fields)
        except Exception as error:
            print(f"[VISION] image probe failed at step {step}: {error}")
            return
        if gain is not None:
            vision.probe_metrics = {"vision_image_gain": gain}
