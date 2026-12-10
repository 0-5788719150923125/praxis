"""Device topology (praxis/trainers/strategy.py), with real processes.

Two Gloo processes on the CPU stand in for two GPUs. What has to hold: the
replicas stay identical, two processes training one batch each take the same
step as one process accumulating both, a checkpoint written under DDP resumes
to the same weights, and a stop on one rank stops every rank.
"""

import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from praxis.callbacks.base import Callback
from praxis.trainers import strategy
from praxis.trainers.trainer import Trainer
from tests.trainers.test_trainer import Counter, Tiny, _batch


class RankStream:
    """Rank r of w reads batches r, r+w, r+2w, ... of one shared stream."""

    def __init__(self, rank, world):
        self.rank, self.world, self.position = rank, world, 0

    def __iter__(self):
        while True:
            batch = _batch(self.position * self.world + self.rank)
            self.position += 1
            yield batch


class RankData:
    def __init__(self, rank=0, world=1):
        self.stream = RankStream(rank, world)

    def train_dataloader(self):
        return self.stream

    def val_dataloader(self):
        return [_batch(2000 + i, rows=2) for i in range(4)]

    def state_dict(self):
        return {"position": self.stream.position}

    def load_state_dict(self, state):
        self.stream.position = state["position"]


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, task, out_dir):
    os.environ.update(
        {
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(world),
            "LOCAL_WORLD_SIZE": str(world),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
        }
    )
    torch.manual_seed(0)
    result = task(rank, world, out_dir)
    torch.save(result, os.path.join(out_dir, f"rank{rank}.pt"))


def _spawn(task, tmp_path, world=2):
    port = _port()
    mp.spawn(_worker, args=(world, port, task, str(tmp_path)), nprocs=world)
    return [torch.load(tmp_path / f"rank{r}.pt") for r in range(world)]


def _weights(module):
    return [p.detach().clone() for p in module.parameters()]


def _train(rank, world, out_dir, max_steps=4, ckpt=None, save=None, stop_at=None):
    module = Tiny()
    callbacks = [Counter()]
    if stop_at is not None:

        class StopOnRankZero(Callback):
            def on_train_batch_end(self, trainer, module, outputs, batch, idx):
                if trainer.global_rank == 0 and idx == stop_at:
                    trainer.should_stop = True
                    trainer.stop_signal = 15

        callbacks.append(StopOnRankZero())
    if save:

        class SaveAtTheEnd(Callback):
            def on_train_batch_end(self, trainer, module, outputs, batch, idx):
                if trainer.global_step == max_steps:
                    trainer.save_checkpoint(save)

        callbacks.append(SaveAtTheEnd())
    trainer = Trainer(
        max_steps=max_steps,
        gradient_clip_val=1.0,
        val_every=2,
        callbacks=callbacks,
    )
    trainer.fit(module, RankData(rank, world), ckpt_path=ckpt)
    return {
        "weights": _weights(module),
        "step": trainer.global_step,
        "batches": trainer.batch_count,
        "val": float(trainer.callback_metrics["val_rows"]),
        "stop_signal": trainer.stop_signal,
        "position": trainer.datamodule.stream.position,
    }


def _train_two(rank, world, out_dir):
    return _train(rank, world, out_dir)


def test_two_processes_match_one_accumulating_both(tmp_path):
    results = _spawn(_train_two, tmp_path)
    for a, b in zip(results[0]["weights"], results[1]["weights"]):
        assert torch.equal(a, b), "replicas diverged"

    torch.manual_seed(0)
    single = Tiny()
    trainer = Trainer(max_steps=4, gradient_clip_val=1.0, accumulate_grad_batches=2)
    trainer.fit(single, RankData())
    for a, b in zip(_weights(single), results[0]["weights"]):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert results[0]["step"] == 4 and results[0]["batches"] == 4


def _save_mid(rank, world, out_dir):
    return _train(rank, world, out_dir, max_steps=2, save=f"{out_dir}/mid.ckpt")


def _resume(rank, world, out_dir):
    return _train(rank, world, out_dir, max_steps=4, ckpt=f"{out_dir}/mid.ckpt")


def test_a_ddp_checkpoint_resumes_every_rank_where_it_was(tmp_path):
    straight = _spawn(_train_two, tmp_path)
    _spawn(_save_mid, tmp_path)
    checkpoint = torch.load(tmp_path / "mid.ckpt", weights_only=False)
    # One data position per rank.
    assert checkpoint["datamodule_states"] == [{"position": 2}, {"position": 2}]
    resumed = _spawn(_resume, tmp_path)
    for rank in range(2):
        assert resumed[rank]["position"] == straight[rank]["position"]
        for a, b in zip(straight[rank]["weights"], resumed[rank]["weights"]):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


def _stop(rank, world, out_dir):
    return _train(rank, world, out_dir, max_steps=100, stop_at=2)


def test_a_stop_on_one_rank_stops_every_rank_at_the_same_step(tmp_path):
    results = _spawn(_stop, tmp_path)
    assert [r["step"] for r in results] == [3, 3]
    assert [r["stop_signal"] for r in results] == [15, 15]


def test_validation_means_cover_every_rank(tmp_path):
    results = _spawn(_train_two, tmp_path)
    # Each rank sees the same 4 two-row batches here, so the mean is 2 on both.
    assert results[0]["val"] == results[1]["val"] == 2.0


def test_topology_for_a_bare_cuda_device_on_several_gpus(monkeypatch):
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(strategy, "_cuda_count", lambda: 4)
    monkeypatch.setattr(strategy.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(strategy, "_SELF_LAUNCHED", False)
    cfg = SimpleNamespace(
        device="cuda", num_nodes=2, node_rank=1, master_addr="10.0.0.1",
        master_port=1234, local_rank=0,
    )
    exported = ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "RANK", "LOCAL_RANK",
                "NODE_RANK", "MASTER_ADDR", "MASTER_PORT")
    saved = {key: os.environ.get(key) for key in exported}
    try:
        strategy.prepare_topology(cfg)
        assert os.environ["WORLD_SIZE"] == "8"
        assert os.environ["RANK"] == "4"
        assert os.environ["MASTER_ADDR"] == "10.0.0.1"
        assert cfg.device == "cuda:0"
        assert strategy._SELF_LAUNCHED
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_a_single_device_is_left_alone(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    cfg = SimpleNamespace(device="cuda:3", num_nodes=1, node_rank=0, local_rank=0)
    strategy.prepare_topology(cfg)
    assert cfg.device == "cuda:3"
    assert "WORLD_SIZE" not in os.environ
