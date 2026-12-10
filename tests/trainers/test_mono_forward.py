"""Mono-Forward on the shared training loop (praxis/trainers/mono_forward).

What has to hold: no gradient crosses a layer boundary; each layer steps its
own optimizer right after its own backward, before the next layer runs (after
its last visit, under recurrent depth, with every visit in that update); the
loop drives it like any module (loss falls, checkpoints resume, two processes
match one accumulating both); and decoding runs the route it trains.
"""

import os

import pytest
import torch

from praxis import PraxisConfig, PraxisForCausalLM
from praxis.losses.layer_wise import compute_layer_wise_loss
from praxis.trainers.mono_forward import (
    MonoForwardLM,
    MonoForwardTrainer,
    attach_layer_projections,
    inference_model,
)
from praxis.trainers.mono_forward.optimizer import build_layerwise
from praxis.trainers.trainer import Trainer
from tests.trainers.test_strategy import _spawn


def _config(depth=2, num_layers=2):
    return PraxisConfig(
        vocab_size=64,
        hidden_size=16,
        embed_size=16,
        num_heads=4,
        depth=depth,
        num_layers=num_layers,
        max_length=32,
        decoder_type="sequential",
        attention_type="modular",
        encoder_type=None,
        tie_weights=False,
    )


def _module(depth=2, num_layers=2, lr=0.05, seed=0):
    torch.manual_seed(seed)
    model = PraxisForCausalLM(_config(depth, num_layers))
    attach_layer_projections(model)
    optimizer, scheduler = build_layerwise(
        model,
        lambda module: torch.optim.Adam(module.parameters(), lr=lr * 0.1),
        lambda opt: torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0),
    )
    return MonoForwardTrainer(model, optimizer, scheduler, {"no_compile": True})


def _ids(i, rows=2, length=12):
    g = torch.Generator().manual_seed(i)
    return torch.randint(4, 64, (rows, length), generator=g)


class Stream:
    def __init__(self, rank=0, world=1, fixed=False):
        self.rank, self.world, self.fixed, self.position = rank, world, fixed, 0

    def __iter__(self):
        while True:
            index = 0 if self.fixed else self.position * self.world + self.rank
            self.position += 1
            yield {"input_ids": _ids(index)}


class Data:
    def __init__(self, rank=0, world=1, fixed=False):
        self.stream = Stream(rank, world, fixed)

    def train_dataloader(self):
        return self.stream

    def val_dataloader(self):
        return [{"input_ids": _ids(1000 + i)} for i in range(2)]

    def state_dict(self):
        return {"position": self.stream.position}

    def load_state_dict(self, state):
        self.stream.position = state["position"]


def _trainer(max_steps, accumulate=1, **kwargs):
    return Trainer(
        device="cpu",
        max_steps=max_steps,
        accumulate_grad_batches=accumulate,
        val_every=0,
        logger=None,
        callbacks=[],
        **kwargs,
    )


def _local_grads(module, ids):
    """Each layer's gradient from its own visits' losses alone, by hand."""
    model = module.model
    labels = ids[..., 1:]
    hidden = model.embeds(ids).detach()
    grads = {}
    for step, index in enumerate(module.route):
        layer = model.decoder.locals[index]
        out, *_ = layer(
            hidden.requires_grad_(True),
            attention_mask=None,
            past_key_values=None,
            current_state=None,
            current_depth=step,
            block_ids=None,
        )
        loss = compute_layer_wise_loss(
            out, labels, model.layer_projections[index], model.criterion.main
        )
        params = list(layer.parameters())
        for p, g in zip(params, torch.autograd.grad(loss, params, allow_unused=True)):
            if g is not None:
                grads[p] = grads.get(p, 0) + g
        hidden = out.detach()
    return grads


@pytest.mark.parametrize("depth", [2, 4], ids=["flat", "recurrent"])
def test_each_layer_trains_on_its_own_visits_alone(depth):
    """No gradient crosses a layer boundary, and a layer visited twice (depth 4
    over 2 layers) carries the sum of both visits."""
    module = _module(depth=depth)
    module.trainer = _trainer(1)
    module.on_train_start()
    module.eval()  # no dropout, so both passes see the same function
    ids = _ids(0)
    expected = _local_grads(module, ids)  # before any layer steps
    module.training_step({"input_ids": ids}, 0)
    for p, g in expected.items():
        torch.testing.assert_close(p.grad, g)


@pytest.mark.parametrize(
    "depth, order",
    [
        (2, ["visit 0", "step 0", "visit 1", "step 1"]),
        (4, ["visit 0", "visit 1", "visit 0", "step 0", "visit 1", "step 1"]),
    ],
    ids=["flat", "recurrent"],
)
def test_each_layer_steps_its_own_optimizer_before_the_next_layer_runs(depth, order):
    module = _module(depth=depth)
    module.trainer = _trainer(1)
    module.on_train_start()
    assert len(module.optimizer.layers) == module.num_layers
    events = []
    for i, layer in enumerate(module.model.decoder.locals):
        layer.register_forward_pre_hook(lambda *_, i=i: events.append(f"visit {i}"))
        opt = module.optimizer.layers[i]
        opt.step = (lambda step, i: lambda *a: (events.append(f"step {i}"), step(*a)))(
            opt.step, i
        )
    module.training_step({"input_ids": _ids(0)}, 0)
    assert events == order


def test_accumulating_microbatches_defer_every_layer_step():
    module = _module()
    trainer = _trainer(1, accumulate=2)
    module.trainer = trainer
    module.on_train_start()
    before = [p.detach().clone() for p in module.parameters()]
    trainer.stepping = False
    module.training_step({"input_ids": _ids(0)}, 0)
    assert all(torch.equal(a, b) for a, b in zip(before, module.parameters()))


def test_loss_falls_and_a_checkpoint_resumes_to_the_same_weights(tmp_path):
    module = _module()
    trainer = _trainer(6)
    trainer.fit(module, Data(fixed=True))
    first = trainer.callback_metrics["loss"].item()
    for _ in range(3):
        trainer = _trainer(trainer.global_step + 10)
        trainer.fit(module, Data(fixed=True))
    assert trainer.callback_metrics["loss"].item() < first
    assert "layer_1_loss" in trainer.callback_metrics

    # Straight to 4, against 2 + resume to 4.
    straight = _module()
    _trainer(4).fit(straight, Data())
    half = _module()
    trainer = _trainer(2)
    trainer.fit(half, Data())
    path = str(tmp_path / "mf.ckpt")
    trainer.save_checkpoint(path)
    assert any(k.startswith("model.layer_projections.") for k in torch.load(
        path, weights_only=False
    )["state_dict"])
    resumed = _module(seed=1)
    _trainer(4).fit(resumed, Data(), ckpt_path=path)
    for a, b in zip(straight.parameters(), resumed.parameters()):
        torch.testing.assert_close(a, b)


def test_validation_scores_the_full_route():
    module = _module(depth=4)
    trainer = _trainer(1)
    trainer.val_every = 1
    trainer.limit_val_batches = 2
    trainer.fit(module, Data())
    assert torch.isfinite(trainer.callback_metrics["val_loss"])
    assert "val_perplexity" in trainer.callback_metrics


def _train_rank(rank, world, out_dir):
    module = _module()
    data = Data(rank, world)
    _trainer(3, accumulate=2 // world).fit(module, data)
    return [p.detach().clone() for p in module.parameters()]


def test_two_processes_match_one_accumulating_both(tmp_path):
    """Mono-Forward runs its own backward, so DDP's reducer is bypassed and the
    loop averages gradients itself before each step."""
    ranks = _spawn(_train_rank, tmp_path)
    for a, b in zip(*ranks):
        torch.testing.assert_close(a, b)
    single = _train_rank(0, 1, str(tmp_path))
    for a, b in zip(ranks[0], single):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_the_face_decodes_through_the_route_and_last_projection():
    module = _module(depth=4)
    model = module.model.eval()
    face = inference_model("mono_forward", model)
    assert isinstance(face, MonoForwardLM)
    assert inference_model("backpropagation", model) is model
    assert face.state_dict() == {}

    ids = _ids(5)
    logits = face(input_ids=ids).logits
    with torch.no_grad():
        hidden = model.embeds(ids)
        for step, index in enumerate(module.route):
            hidden, *_ = model.decoder.locals[index](
                hidden, None, None, None, step, block_ids=None
            )
        expected = model.layer_projections[module.route[-1]](hidden)
    torch.testing.assert_close(logits, expected)

    prepared = face.prepare_inputs_for_generation(ids, past_key_values=object())
    assert prepared["input_ids"] is ids and prepared["use_cache"] is False
    out = face.generate(ids[:1], max_new_tokens=3, do_sample=False)
    assert out.shape == (1, ids.shape[1] + 3)


def test_depth_below_num_layers_is_refused():
    model = PraxisForCausalLM(_config(depth=1, num_layers=2))
    with pytest.raises(RuntimeError, match="depth >= num_layers"):
        attach_layer_projections(model)
