"""Periodic checkpoints: ``model-batch=N.0.ckpt``, the newest few kept, plus
``last.ckpt`` linked to the newest.

The file names are what ``praxis.utils.system.resolve_resume_checkpoint`` and
``praxis.data.runs`` parse, so they stay fixed. ``N`` is the fit-wide index of
the microbatch that completed the saving step.
"""

import os
import re

from praxis.callbacks.base import Callback

_BATCH_FILE = re.compile(r"^model-batch=(\d+)\.0\.ckpt$")


class ModelCheckpoint(Callback):
    """Saves every ``every_n_train_steps`` optimizer steps, in ``on_train_batch_end``.

    Its place in the callback list decides what runs before and after a save:
    callbacks later in the list (validation, the paper build) see the file.
    """

    def __init__(self, dirpath: str, every_n_train_steps: int, save_top_k: int = 3):
        super().__init__()
        self.dirpath = dirpath
        self.every_n_train_steps = int(every_n_train_steps or 0)
        self.save_top_k = int(save_top_k)
        self._last_saved_step = None

    def on_train_start(self, trainer, module):
        # A resumed fit starts on the step its checkpoint was saved at.
        self._last_saved_step = trainer.global_step

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        step = trainer.global_step
        if (
            self.every_n_train_steps < 1
            or step == 0
            or step % self.every_n_train_steps != 0
            or step == self._last_saved_step
        ):
            return
        self._last_saved_step = step
        path = os.path.join(self.dirpath, f"model-batch={int(batch_idx)}.0.ckpt")
        # Every rank takes part (each contributes its data position); rank 0
        # writes the file.
        trainer.save_checkpoint(path)
        if not trainer.is_global_zero:
            return
        self._link_last(path)
        self._prune()

    def _link_last(self, path: str) -> None:
        """Point ``last.ckpt`` at ``path`` (relative, swapped in atomically)."""
        link = os.path.join(self.dirpath, "last.ckpt")
        partial = f"{link}.partial"
        if os.path.lexists(partial):
            os.remove(partial)
        os.symlink(os.path.basename(path), partial)
        os.replace(partial, link)

    def _prune(self) -> None:
        """Keep the ``save_top_k`` newest batch checkpoints."""
        if self.save_top_k < 0:
            return
        found = []
        for name in os.listdir(self.dirpath):
            match = _BATCH_FILE.match(name)
            if match:
                found.append((int(match.group(1)), name))
        found.sort(reverse=True)
        for _, name in found[self.save_top_k :]:
            try:
                os.remove(os.path.join(self.dirpath, name))
            except OSError:
                pass
