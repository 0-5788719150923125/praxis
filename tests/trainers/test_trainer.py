"""The training loop (praxis/trainers/trainer.py), on a tiny regression model.

Each test pins one thing the loop owes its callbacks or a resume: the order of
hooks, loss scaling under accumulation, the validation cadence and average,
when a new accumulation factor takes effect, and a save/resume that continues
exactly where an uninterrupted fit would be.
"""

import os

import pytest
import torch

from praxis.callbacks.base import Callback
from praxis.callbacks.checkpoint import ModelCheckpoint
from praxis.trainers.trainer import Trainer


def _batch(i, rows=2):
    g = torch.Generator().manual_seed(i)
    x = torch.randn(rows, 4, generator=g)
    return {"input_ids": x, "y": x.sum(-1, keepdim=True) * 0.5}


class Stream:
    """An endless, resumable stream of batches; ``position`` is checkpointed."""

    def __init__(self, rows=2):
        self.rows = rows
        self.position = 0

    def __iter__(self):
        while True:
            batch = _batch(self.position, self.rows)
            self.position += 1
            yield batch


class Data:
    def __init__(self, rows=2, val_batches=3):
        self.stream = Stream(rows)
        self.val = [_batch(1000 + i, rows=i + 1) for i in range(val_batches)]

    def train_dataloader(self):
        return self.stream

    def val_dataloader(self):
        return self.val

    def state_dict(self):
        return {"position": self.stream.position}

    def load_state_dict(self, state):
        self.stream.position = state["position"]


class Tiny(torch.nn.Module):
    def __init__(self, lr=0.1):
        super().__init__()
        torch.manual_seed(0)
        self.model = torch.nn.Linear(4, 1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: 1.0 / (1 + step)
        )
        self.hparams = {"hparams": {"lr": lr}}
        self.trainer = None
        self.events = []
        self.num_tokens = 0

    def configure_optimizers(self):
        return self.optimizer, self.scheduler

    def log(self, name, value, **kwargs):
        self.trainer.log(name, value, **kwargs)

    def log_dict(self, metrics, **kwargs):
        self.trainer.log_dict(metrics, **kwargs)

    def training_step(self, batch, batch_idx):
        loss = torch.nn.functional.mse_loss(self.model(batch["input_ids"]), batch["y"])
        self.num_tokens += batch["input_ids"].numel()
        self.log("loss", loss, prog_bar=True)
        self.log("batch", batch_idx)
        return loss

    def validation_step(self, batch, batch_idx):
        rows = batch["input_ids"].size(0)
        self.log("val_rows", float(rows), batch_size=rows)
        self.log("val_training_flag", float(self.training))

    def on_after_backward(self):
        self.events.append("module.on_after_backward")

    def on_save_checkpoint(self, checkpoint):
        checkpoint["num_tokens"] = self.num_tokens

    def on_load_checkpoint(self, checkpoint):
        self.num_tokens = checkpoint["num_tokens"]


class Recorder(Callback):
    def __init__(self, events):
        self.events = events

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        self.events.append(("batch_start", batch_idx, trainer.global_step))

    def on_after_backward(self, trainer, module):
        self.events.append("callback.on_after_backward")

    def on_before_optimizer_step(self, trainer, module, optimizer):
        grad = module.model.weight.grad.norm().item()
        self.events.append(("before_step", trainer.global_step, grad))

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.events.append(("batch_end", batch_idx, trainer.global_step))

    def on_validation_start(self, trainer, module):
        self.events.append(("val_start", trainer.global_step))

    def on_validation_end(self, trainer, module):
        self.events.append(("val_end", trainer.global_step))


def _fit(module=None, data=None, callbacks=(), ckpt_path=None, **kwargs):
    module = module or Tiny()
    data = data or Data()
    kwargs.setdefault("max_steps", 4)
    trainer = Trainer(callbacks=list(callbacks), **kwargs)
    trainer.fit(module, data, ckpt_path=ckpt_path)
    return trainer, module, data


def test_hooks_run_callbacks_first_and_count_optimizer_steps():
    module = Tiny()
    _, _, _ = _fit(module, callbacks=[Recorder(module.events)], accumulate_grad_batches=2, max_steps=2)
    starts = [e for e in module.events if isinstance(e, tuple) and e[0] == "batch_start"]
    ends = [e for e in module.events if isinstance(e, tuple) and e[0] == "batch_end"]
    steps = [e for e in module.events if isinstance(e, tuple) and e[0] == "before_step"]
    assert [s[1] for s in starts] == [0, 1, 2, 3]
    # global_step counts optimizer steps: it moves only on every second batch.
    assert [e[2] for e in ends] == [0, 1, 1, 2]
    assert [s[1] for s in steps] == [0, 1]
    backward = [e for e in module.events if isinstance(e, str)]
    assert backward[:2] == ["callback.on_after_backward", "module.on_after_backward"]


def test_accumulated_microbatches_match_one_full_batch():
    """Loss divided by the factor: two halves step exactly like the whole."""
    full = Tiny()
    _fit(full, Data(rows=4), max_steps=1)

    class Halves(Data):
        def train_dataloader(self):
            whole = _batch(0, rows=4)
            return iter(
                [{k: v[:2] for k, v in whole.items()}, {k: v[2:] for k, v in whole.items()}]
            )

    halves = Tiny()
    _fit(halves, Halves(), accumulate_grad_batches=2, max_steps=1)
    assert torch.allclose(full.model.weight, halves.model.weight, atol=1e-6)
    assert torch.allclose(full.model.bias, halves.model.bias, atol=1e-6)


def test_validation_cadence_is_in_optimizer_steps():
    module = Tiny()
    _fit(module, callbacks=[Recorder(module.events)], accumulate_grad_batches=3, val_every=2, max_steps=4)
    assert [e for e in module.events if isinstance(e, tuple) and e[0] == "val_start"] == [
        ("val_start", 2),
        ("val_start", 4),
    ]


def test_validation_means_are_weighted_and_run_in_eval_mode():
    trainer, module, _ = _fit(val_every=1, max_steps=1)
    # Batches of 1, 2 and 3 rows, each logging its row count, weighted by rows.
    assert trainer.callback_metrics["val_rows"].item() == pytest.approx(14 / 6)
    assert trainer.callback_metrics["val_training_flag"].item() == 0.0
    assert module.training, "train mode is restored after validation"
    # Training values persist next to validation ones.
    assert "loss" in trainer.callback_metrics


def test_limit_val_batches():
    trainer, _, _ = _fit(val_every=1, max_steps=1, limit_val_batches=1)
    assert trainer.callback_metrics["val_rows"].item() == 1.0


def test_a_new_accumulation_factor_waits_for_the_next_cycle():
    class Governor(Callback):
        def __init__(self):
            self.stepped_at = []

        def on_before_optimizer_step(self, trainer, module, optimizer):
            self.stepped_at.append(trainer.batch_count)

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            # Changed mid-cycle (batch 0) and at a boundary: neither may cut
            # the open cycle short.
            if batch_idx in (0, 1):
                trainer.accumulate_grad_batches = 3

    governor = Governor()
    _fit(callbacks=[governor], accumulate_grad_batches=2, max_steps=3)
    # Cycle 1 keeps its factor of 2 (batches 0-1); later cycles take 3.
    assert governor.stepped_at == [1, 4, 7]


def test_callbacks_see_unclipped_gradients():
    module = Tiny(lr=0.0)
    recorder = Recorder(module.events)

    class Clipped(Callback):
        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.norm = module.model.weight.grad.norm().item()

    clipped = Clipped()
    _fit(module, callbacks=[recorder, clipped], gradient_clip_val=1e-3, max_steps=1)
    seen = [e[2] for e in module.events if isinstance(e, tuple) and e[0] == "before_step"][0]
    assert seen > 1e-3
    assert clipped.norm <= 1e-3 + 1e-9


def test_logger_receives_training_and_validation_metrics():
    class Logger:
        def __init__(self):
            self.rows = []
            self.hparams = None
            self.status = None

        def log_metrics(self, metrics, step):
            self.rows.append((step, dict(metrics)))

        def log_hyperparams(self, params):
            self.hparams = params

        def finalize(self, status):
            self.status = status

    logger = Logger()
    _fit(logger=logger, log_every_n_steps=2, val_every=4, max_steps=4)
    steps = [step for step, _ in logger.rows]
    assert steps == [2, 4, 4]
    assert "loss" in logger.rows[0][1]
    assert "val_rows" in logger.rows[2][1]
    assert logger.hparams == {"hparams": {"lr": 0.1}}
    assert logger.status == "success"


def test_should_stop_ends_the_fit_between_batches():
    class Stopper(Callback):
        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if batch_idx == 2:
                trainer.should_stop = True
                trainer.stop_signal = 2

    trainer, _, _ = _fit(callbacks=[Stopper()], max_steps=100)
    assert trainer.batch_count == 3
    assert trainer.stop_signal == 2


def test_an_exception_runs_on_exception_and_teardown_then_propagates():
    class Hooks(Callback):
        def __init__(self):
            self.seen = []

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            raise RuntimeError("boom")

        def on_exception(self, trainer, module, exception):
            self.seen.append(("exception", str(exception)))

        def teardown(self, trainer, module, stage):
            self.seen.append(("teardown", stage))

    hooks = Hooks()
    with pytest.raises(RuntimeError, match="boom"):
        _fit(callbacks=[hooks])
    assert hooks.seen == [("exception", "boom"), ("teardown", "fit")]


class Counter(Callback):
    """A callback with checkpointed state."""

    def __init__(self):
        self.count = 0

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.count += 1

    def state_dict(self):
        return {"count": self.count}

    def load_state_dict(self, state):
        self.count = state["count"]


def test_resume_continues_exactly_where_the_uninterrupted_fit_is(tmp_path):
    kwargs = dict(accumulate_grad_batches=2, gradient_clip_val=1.0)
    straight, straight_module, straight_data = _fit(callbacks=[Counter()], max_steps=6, **kwargs)

    first, first_module, _ = _fit(callbacks=[Counter()], max_steps=3, **kwargs)
    path = str(tmp_path / "mid.ckpt")
    first.save_checkpoint(path)

    counter = Counter()
    resumed, resumed_module, resumed_data = _fit(
        callbacks=[counter], max_steps=6, ckpt_path=path, **kwargs
    )
    assert resumed.global_step == straight.global_step == 6
    assert resumed.batch_count == straight.batch_count == 12
    assert counter.count == 12
    assert resumed_module.num_tokens == straight_module.num_tokens
    assert resumed_data.stream.position == straight_data.stream.position
    for a, b in zip(straight_module.parameters(), resumed_module.parameters()):
        assert torch.allclose(a, b)
    assert resumed.lr_schedulers[0].get_last_lr() == straight.lr_schedulers[0].get_last_lr()
    momentum = lambda m: [s["momentum_buffer"] for s in m.optimizer.state.values()]
    for a, b in zip(momentum(straight_module), momentum(resumed_module)):
        assert torch.allclose(a, b)


def test_model_checkpoint_names_keeps_and_links(tmp_path):
    directory = str(tmp_path / "model")
    _fit(
        callbacks=[ModelCheckpoint(directory, every_n_train_steps=1, save_top_k=2)],
        accumulate_grad_batches=2,
        max_steps=4,
    )
    files = sorted(os.listdir(directory))
    # Saved at the batch that completed each step: 1, 3, 5, 7; newest two kept.
    assert files == ["last.ckpt", "model-batch=5.0.ckpt", "model-batch=7.0.ckpt"]
    assert os.readlink(os.path.join(directory, "last.ckpt")) == "model-batch=7.0.ckpt"

    # A resume does not re-save the step it resumed at.
    saver = ModelCheckpoint(directory, every_n_train_steps=1, save_top_k=10)
    _fit(
        callbacks=[saver],
        accumulate_grad_batches=2,
        max_steps=5,
        ckpt_path=os.path.join(directory, "last.ckpt"),
    )
    assert sorted(os.listdir(directory)) == [
        "last.ckpt",
        "model-batch=5.0.ckpt",
        "model-batch=7.0.ckpt",
        "model-batch=9.0.ckpt",
    ]


def test_more_than_one_process_is_a_named_error(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(NotImplementedError, match="single-device"):
        Trainer()


def test_callbacks_can_log():
    class Logs(Callback):
        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.log("from_callback", 3.0)

    trainer, _, _ = _fit(callbacks=[Logs()], max_steps=1)
    assert trainer.callback_metrics["from_callback"].item() == 3.0
