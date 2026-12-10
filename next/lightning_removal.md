# Removing Lightning: own the training loop in plain PyTorch, add a framework only for a named use

> Status: **built, 2026-12-09.** Lightning is gone: `praxis/trainers/trainer.py`
> is the loop, `praxis/callbacks/base.py` the callback contract,
> `praxis/trainers/strategy.py` the device seam. All nine steps are done. DDP
> (Section 4) is native: `--device cuda` starts one process per GPU (or launch
> with `torchrun`), `--num-nodes` with the rendezvous flags spans machines, the
> HF stream is split by rank, and observers and services run on global rank 0.
> Tested with real Gloo processes (one GPU here, so NCCL is untested).
> Mono-forward (step 9) is a training module on the shared loop
> (`praxis/trainers/mono_forward/module.py`); the Ray backend and its `--ray-*`
> flags are retired. Parity: on identical data the
> new loop matches the Lightning reference's per-step learning rate and tracks
> its loss within about 0.005; the gap is the old `AccumulationSchedule`, whose
> `{1: factor}` schedule ran the first two optimizer steps on one microbatch
> each (the second at half scale), shifting every later cycle by one batch. Two
> fresh runs give bit-identical weights; a resume restores step, schedule and
> optimizer state exactly, and differs only where the data pipeline already did
> (the HF shuffle buffer refills on resume). SIGTERM exits 143, SIGINT 130.
>
> The plan as written follows. The audit below was
> taken at commit `0b9829ce` with `lightning 2.6.1` installed. Opened from a
> question about how much Praxis still gains from PyTorch Lightning. The
> impression behind the question: Praxis uses Lightning for the shape of a
> training loop, some dataset management, and a little distributed support that
> no run exercises; Lightning seems less popular than it once was; and the
> preferred direction is a pure PyTorch baseline, with a framework added only
> where a specific use calls for one. A second concern followed the first
> answer: multi-GPU and multi-node training are not free to lose, because other
> users of the code would want them even though no Praxis run uses them.
>
> Short answer: the audit supports removal. Praxis uses a narrow slice of
> Lightning and carries several workarounds for the rest. Multi-GPU does not
> have to be lost: PyTorch ships the distributed machinery itself (Section 4),
> and the multi-GPU path Praxis has today is wired but shows signs of never
> having been run. The plan is nine steps (Section 6), each leaving the repo
> runnable. The popularity claim was not checked; Lightning is still released
> (2.6.6 is the newest on PyPI), so abandonment is not the argument. Fit is.
>
> Siblings: [model_sharing.md](model_sharing.md) (its design reads fields of the
> Lightning checkpoint; Section 5.4).

---

## 1. Where this lands

| What Lightning provides | Used here | Replacement | Size and risk |
|---|---|---|---|
| Fit loop: accumulation, clipping, optimizer and scheduler stepping, `max_steps` | Yes | A step-based loop that counts optimizer steps, about 200 lines | Small. The order of operations must match (Section 7) |
| Validation cadence | Yes, and fought: the governor repoints it every batch | `global_step % val_every == 0` | Small. Deletes code |
| Callback dispatch | Yes: 22 callbacks, 18 hooks | An owned `Callback` base with the same hook names | One import line per file |
| `self.log_dict`, `callback_metrics`, loggers | Yes | A metrics dict on the trainer | Small. Validation averaging must match |
| `ModelCheckpoint` and `ckpt_path` resume | Yes | `torch.save` of an explicit dict; newest 3 kept; `last.ckpt` link | Medium. The highest-risk piece |
| Precision plugin | Yes, 4 profiles | `cast_module` already casts; `torch.autocast` plus `GradScaler` for `16-mixed` | Small. Only fp16 is non-trivial |
| Moving each batch to the device | Yes, silently | One recursive `.to(device)` | Trivial, and easy to forget |
| SIGINT and SIGTERM handling | Yes, and fought | One handler sets `should_stop` | Small. Deletes code |
| DDP strategy, multi-node | Requested on every `--device cuda` run; no sign of a multi-GPU run | Native `DistributedDataParallel` behind a seam (Section 4) | Deferred. Needs data sharding under any framework |
| `LightningDataModule` | Base class only | A plain class | Trivial |
| `CSVLogger`, `WandbLogger`, `TQDMProgressBar` | Fallback logger; wandb integration; bar only without the dashboard | Direct `wandb.log`; `tqdm`; drop the CSV fallback if nothing reads it | Small |
| `seed_everything` | No. `praxis/trainers/seed.py` is already its own | Nothing | None |

---

## 2. What Lightning does here today

Numbers from the audit:

- **One `LightningModule`**: `BackpropagationTrainer`
  (`praxis/trainers/backpropagation.py`, 890 lines), automatic optimization.
- **One `LightningDataModule`**: `PraxisDataModule` (`praxis/data/datamodule.py`,
  184 lines). It uses `train_dataloader`, `val_dataloader`, `state_dict`,
  `load_state_dict` and the two checkpoint hooks. Nothing else.
- **22 callbacks**: 21 `Callback` subclasses plus `AccumulationSchedule` (a
  `GradientAccumulationScheduler` subclass). 4,884 lines in
  `praxis/callbacks/lightning/`, plus `integrations/odtrta/callback.py`.
  Section 9 lists each one with its hooks.
- **Trainer arguments** actually set (`praxis/trainers/runtime.py:33`):
  accelerator, strategy, devices, num_nodes, max_steps, precision, gradient
  clip (norm), benchmark, detect_anomaly, val_check_interval,
  limit_val_batches, log_every_n_steps, logger, callbacks. Epochs are off
  (`max_epochs=-1`), the sanity check is off, the model summary is off.
- **`ModelCheckpoint`** (`praxis/callbacks/builder.py:81`): every `save_every`
  optimizer steps, newest 3 kept (`monitor="batch"`, `mode="max"`), `last.ckpt`
  as a symlink, files named `model-batch=N.0.ckpt`.
- **Wrappers with one backend behind them**: `praxis/trainers/trainer.py`
  (140 lines), `lightning_trainer.py` (192), `base.py` (187), `module.py` (72),
  `trainers/datamodule.py` (49). They were written to make Praxis
  framework-agnostic and only ever had Lightning underneath.
- **The mono-forward trainers do not use Lightning at all.**
  `MonoForwardTrainer` (`praxis/trainers/mono_forward/trainer.py`, 2,231 lines)
  has its own `fit`, its own checkpoint file (`mono_forward.pt`), and receives
  none of the 22 callbacks. It repeats the terminal, metrics and dynamics
  logging inline; the comments at lines 209, 941, 1254, 1443 and 1556 each
  point at the callback being imitated.

---

## 3. What it costs today

Each item is a place where Praxis works around Lightning instead of using it.

1. **Validation cadence.** Lightning counts raw dataloader batches. Praxis
   counts optimizer steps, and under the batch governor the ratio between the
   two moves. So `GNSBatchGovernor._patch_val_cadence`
   (`praxis/callbacks/lightning/governor.py:347`) rewrites
   `trainer.val_check_batch` after every batch, `runtime.py:41` parks the check
   on a value that never fires, and `_aligned` (`governor.py:382`) reads
   `trainer.fit_loop.epoch_loop.batch_progress.current.ready`, an internal.
2. **The fit-wide batch counter.** `backpropagation.py:209` reads
   `trainer.fit_loop.epoch_loop.total_batch_idx`, another internal, because the
   hook's `batch_idx` restarts at 0 on resume.
3. **The prefetch lead.** Lightning's `_PrefetchDataFetcher` builds microbatch
   N+1 before the hooks for N run, on every unsized loader.
   `praxis/data/batch_schedule.py:49` documents it; `BatchSchedule` measures the
   lead and carries the in-flight count across cycle restarts.
4. **torch.compile.** The optimizer is left uncompiled
   (`backpropagation.py:73`) because compiling its `step` pulls Lightning's
   closure hooks into the trace.
5. **SIGTERM.** Lightning raises `SIGTERMException`, a `SystemExit` with no
   code, which once made a killed run report exit 0. `runtime.py:196` is the
   branch that catches it.
6. **Stopping.** `signal_handler.py` (342 lines) writes `limit_val_batches`,
   `num_sanity_val_steps` and `check_val_every_n_epoch` to talk Lightning out
   of validating during shutdown, and keeps a watchdog timer "to force exit if
   Lightning doesn't stop" (line 248).
7. **Precision.** Each profile in `praxis/trainers/precision.py` carries a
   `lightning` string, and `cast_module` repeats the plugin's cast so the
   optimizer is built against the right dtype.
8. **Two worlds of callbacks.** The callbacks are typed against Lightning's
   trainer, so the mono-forward trainer cannot receive them (Section 2).
9. **Dependencies.** `lightning` pulls `pytorch-lightning`, `torchmetrics` and
   `lightning-utilities`. Nothing in Praxis imports `torchmetrics` directly.

---

## 4. Multi-GPU and multi-node

### 4.1 What PyTorch has natively

All of the mechanism. Lightning's DDP strategy is a wrapper over these:

- **`torch.distributed`**: process groups and collectives (`all_reduce`,
  `barrier`), over NCCL on GPUs or Gloo on CPUs.
- **`torch.nn.parallel.DistributedDataParallel`**: wraps the model; each
  process runs its own forward and backward, and gradients are averaged across
  processes before the step. It has `find_unused_parameters` (what Praxis asks
  Lightning for today) and a `no_sync()` context for the non-stepping batches
  of gradient accumulation.
- **`torchrun`**: the launcher. Starts one process per GPU, sets `RANK`,
  `LOCAL_RANK` and `WORLD_SIZE`, and handles multi-node rendezvous.
- **`DistributedSampler`**: splits a map-style dataset across ranks. It does
  not apply to an `IterableDataset`, which must split itself.
- **`SyncBatchNorm`** and **FSDP** (parameters sharded across devices), for
  when they are wanted.

### 4.2 What Lightning adds on top

Convenience, not capability:

- launching: it re-runs the script once per device as a subprocess, which is
  why `praxis/data/runs.py:92` notes that every rank re-enters `main()`;
- injecting `DistributedSampler` into map-style loaders;
- `sync_dist=True` to reduce a logged metric across ranks;
- running checkpoints and loggers on rank 0 only;
- cluster environment detection (SLURM and others).

Written by hand for the single-node case this is roughly 100 to 200 lines:
`init_process_group`, the DDP wrap, `no_sync()` inside accumulation, an
`all_reduce` for logged metrics, and rank-0 gating of checkpoints and side
effects. Several callbacks already gate on rank (Section 9).

### 4.3 The state of multi-GPU in Praxis today

Read from the code. **Not run.**

- `runtime.py:59` asks for `ddp_find_unused_parameters_true` with
  `devices="auto"` whenever `--device cuda` is given. On a host with several
  GPUs, Lightning would start one process per GPU.
- **The data stream has no rank term.** Training data is an `IterableDataset`
  (`batch_size=None`), so Lightning injects no sampler. Nothing in
  `praxis/data/` reads a rank or world size, and every rank calls
  `seed_everything(cfg.seed)` (`praxis/data/runs.py:97`). The ranks would most
  likely draw the same batches, which makes N GPUs compute one gradient N
  times.
- The governor detects `world_size > 1` and holds its initial batch
  (`governor.py:192`): its estimator is not rank-consistent.
- Validation logging sets `sync_dist=False` "to prevent deadlocks in
  multi-node setups" (`backpropagation.py:658`).

So what removal would take away is wiring that has not been validated. A
multi-GPU feature that works needs the data stream split by rank whichever
framework sits above it, and that split is the larger job.

### 4.4 Options for offering it

| Option | Dependency | What it gives | Cost |
|---|---|---|---|
| A. Native DDP behind a seam in the owned loop | None | Single-node multi-GPU; multi-node through `torchrun` | 100 to 200 lines, plus the rank split of the data |
| B. Lightning Fabric | `lightning` stays (or the smaller `lightning-fabric`) | Device, precision and DDP handling with an owned loop | Keeps the dependency this plan removes |
| C. Hugging Face Accelerate | `accelerate` (already installed when the `peft` extra is, version 1.15.0 here) | `prepare(model, optimizer, loader)`, metric gathering, a launcher | A framework in the loop's core path |

### 4.5 Position

Build the owned loop so the distributed parts sit behind one small object
(Section 5.8), ship it single-device, and add option A when someone needs it.
That matches the stated direction: pure PyTorch as the baseline, a framework
only for a named use. Option B or C can sit behind the same seam later if
option A proves to be too much to maintain.

The choice should be automatic, not a flag: a run started under `torchrun`
(`WORLD_SIZE > 1` in the environment) takes the DDP path; any other run takes
the single-device path.

---

## 5. The target, stated exactly

### 5.1 The callback contract

One base class, owned by Praxis, with these no-op methods. The names and
argument order are Lightning's, so no callback body changes.

```
on_fit_start(trainer, module)            on_fit_end(trainer, module)
on_train_start(trainer, module)          on_train_end(trainer, module)
on_train_epoch_start(trainer, module)
on_train_batch_start(trainer, module, batch, batch_idx)
on_after_backward(trainer, module)
on_before_optimizer_step(trainer, module, optimizer)
on_train_batch_end(trainer, module, outputs, batch, batch_idx)
on_validation_start(trainer, module)     on_validation_end(trainer, module)
on_validation_batch_start(trainer, module, batch, batch_idx, dataloader_idx=0)
on_validation_batch_end(trainer, module, outputs, batch, batch_idx, dataloader_idx=0)
on_validation_epoch_end(trainer, module)
on_exception(trainer, module, exception)
on_save_checkpoint(trainer, module, checkpoint)
on_load_checkpoint(trainer, module, checkpoint)
teardown(trainer, module, stage)
state_dict()                             load_state_dict(state)
```

Callbacks run in list order. `builder.py:227` relies on that.

### 5.2 The trainer object

What the callbacks read, and so what the owned trainer must expose:

| Attribute | Readers | Note |
|---|---|---|
| `global_step` | 28 sites | Optimizer steps taken |
| `callback_metrics` | 22 sites | Latest logged values; a plain dict |
| `should_stop` | 9 sites | Read and written |
| `accumulate_grad_batches` | 7 sites | Read and written by the governor |
| `datamodule` | 5 sites | |
| `is_global_zero`, `local_rank`, `global_rank`, `node_rank`, `world_size`, `num_nodes` | 12 sites | Constants on one device |
| `logger` | `evaluation.py` | Needs `log_metrics(dict, step)` |
| `optimizers` | `harmonic_weight_rl.py` | A list |
| `callbacks` | `signal_handler.py` | |
| `sanity_checking` | `integrations/odtrta/callback.py` | Always False |

These exist only for the workarounds in Section 3 and go away with them:
`val_check_batch`, `limit_val_batches`, `num_sanity_val_steps`,
`check_val_every_n_epoch`, `fit_loop.*`.

On the module side, callbacks use `module.model`, `module.log_dict`,
`module.log`, `module._handle_batch_format`, `module.device`,
`module.tokenizer`, `module.hparams` and `module.trainer`.
`BackpropagationTrainer` becomes a plain `nn.Module` that keeps those names.

### 5.3 The loop

```
callbacks: on_fit_start, on_train_start
micro = 0
for batch in train_loader:                      # infinite stream, no epochs
    batch = to_device(batch)
    callbacks: on_train_batch_start
    if micro == 0:
        accum = trainer.accumulate_grad_batches # read when a cycle opens
        optimizer.zero_grad()
    with autocast(profile):
        loss = module.training_step(batch, batch_count)
    scaler.scale(loss / accum).backward()       # plain backward without fp16
    callbacks: on_after_backward; then module.on_after_backward
    micro += 1
    stepped = micro == accum
    if stepped:
        scaler.unscale_(optimizer)              # fp16 only
        callbacks: on_before_optimizer_step
        clip_grad_norm_(parameters, clip)
        scaler.step(optimizer); scaler.update() # optimizer.step() without fp16
        scheduler.step()
        global_step += 1; micro = 0
    batch_count += 1
    callbacks: on_train_batch_end
    if stepped and global_step % save_every == 0: save()
    if stepped and global_step % val_every == 0:  validate()
    if should_stop or global_step == max_steps:   break
callbacks: on_train_end, on_fit_end, teardown
```

Three things fall out of counting optimizer steps directly:

- the governor's `_patch_val_cadence`, `_aligned` and `VAL_PARKED` are deleted,
  because a new accumulation factor is read when a cycle opens;
- `AccumulationSchedule` is deleted: the static factor is the trainer's initial
  `accumulate_grad_batches`;
- the loop pulls a batch only when it needs one, so the prefetch lead is zero.
  `BatchSchedule` measures the lead instead of assuming it
  (`batch_schedule.py:172`), so it should keep working; the carrying code can
  then be simplified.

### 5.4 The checkpoint

One dict, saved with `torch.save`:

| Key | Content | Read by |
|---|---|---|
| `state_dict` | `module.state_dict()`; key prefixes unchanged | `tools/probe_*.py`, `praxis/pillars/geometries.py:219`, `spectrum.py:89` |
| `global_step` | Optimizer steps | `tools/probe_calm_codec.py:36` |
| `hyper_parameters` | `{"hparams": ...}` as today | `tools/probe_calm_codec.py:41`; the design in [model_sharing.md](model_sharing.md) |
| `batch_count` | Fit-wide raw batch counter | The `batch` metric and the file name |
| `optimizer`, `scheduler`, `scaler` | Their `state_dict()` | Resume |
| `num_tokens` | From the module | Resume |
| `datamodule_state` | Sampler positions | Resume |
| `callbacks` | `{class name: state_dict()}` | Resume |

File names stay `model-batch=N.0.ckpt` and `last.ckpt`, because
`praxis/utils/system.py:289` and `:332` and `praxis/data/runs.py:114` parse
them. Keeping these keys and names is about the readers in the repo, not about
old checkpoints. A checkpoint written by Lightning will not resume under the
new loop, and no reader for it is planned: make the switch between runs.

State that must round-trip: the module, the optimizer (including wrapper state,
keyed by position since 2026-11-10), the scheduler, the fp16 scaler, the step
and batch counters, `num_tokens`, the dataset positions, and four callbacks.
`GNSBatchGovernor`, `SequenceProbeCallback` and `PeriodicEvaluation` define
`state_dict`; `TerminalInterface` stores `start_time` through the checkpoint
hooks. The module's own `on_load_checkpoint` also pads vocabulary-sized weights
(`_pad_vocab_weights`) and a model with `partial_checkpoint` loads non-strict.

### 5.5 Metrics

`module.log_dict(metrics, ...)` writes into the trainer's metrics dict.

- A training value replaces the previous one. Every `log_every_n_steps` (10)
  the dict goes to `logger.log_metrics`.
- A validation value is averaged over the validation run, weighted by the
  `batch_size` passed with it, and published when validation ends. That is
  what `on_epoch=True` does today.
- `callback_metrics` holds both, as today. `MetricsLoggerCallback` forwards
  every key from it, so nothing downstream changes.
- `sync_dist` becomes a job for the strategy object (Section 5.8).

### 5.6 Precision

`cast_module` already puts the model in the profile's dtype, so the `-true`
profiles (`64-true`, `32-true`, `bf16-true`) need nothing from the loop. Only
`16-mixed` needs `torch.autocast` and a `GradScaler`. The profile's `lightning`
field is renamed to say what it holds.

### 5.7 Signals and exit codes

One handler sets `trainer.should_stop`. The loop checks it between batches and
between validation batches. Exit codes stay 130 for SIGINT and 143 for SIGTERM.
The `SystemExit` branch in `runtime.py` and the knobs `signal_handler.py`
writes are deleted.

### 5.8 The strategy seam

One small object the loop calls, so multi-GPU can be added without touching the
loop:

```
setup(module, optimizer) -> module     # identity, or the DDP wrap
accumulating(module)                   # context: no-op, or DDP no_sync()
reduce(value) -> value                 # identity, or all_reduce mean
is_rank_zero                           # gates checkpoints, loggers, side effects
```

Only the single-device version is built in this plan.

---

## 6. Steps, in order

Each step leaves the repo runnable and can be the last one for a while.

1. **Own the callback import.** Add `praxis/callbacks/base.py` exporting
   `Callback`, at first as a re-export of Lightning's class. Change the 21
   import lines. No behavior changes.
2. **Record a reference run.** Same commit, a short config with a fixed seed,
   on Lightning: loss per step, validation metrics, step time, peak VRAM, and
   one save followed by a resume. This is what Section 7 compares against.
3. **Write the loop and the checkpoint code** (Sections 5.3 to 5.7), with the
   single-device strategy object. Register it under a temporary trainer name
   beside `backpropagation`, so both loops can run the same config. The module
   has to work under both for this step: keep the Lightning class, and give the
   new loop a plain `nn.Module` twin sharing the step methods through a mixin.
4. **Run the parity checks** (Section 7).
5. **Switch.** The new loop becomes `backpropagation`. `praxis.callbacks.base.Callback`
   becomes the owned class. The temporary name and the Lightning module class
   are deleted.
6. **Delete the workarounds**: the governor's cadence patching,
   `AccumulationSchedule`, the `fit_loop` reads, the `SystemExit` branch, the
   stop knobs in `signal_handler.py`. Try compiling the optimizer step again.
7. **Clear the edges**: `PraxisDataModule` loses its base class; the wandb
   integration calls `wandb` directly (`integrations/wandb/main.py:192`); the
   progress bar becomes plain `tqdm`; the CSV fallback logger goes if Section 8
   confirms nothing reads it.
8. **Remove the scaffolding**: `trainers/trainer.py`, `lightning_trainer.py`,
   `module.py`, `trainers/datamodule.py`, the unused parts of `base.py`, the
   `is_lightning_module` flag in `capabilities.py`, the guarded imports in
   `trainers/__init__.py` and `callbacks/__init__.py`. Move
   `praxis/callbacks/lightning/` up to `praxis/callbacks/`. Drop `lightning`
   from `pyproject.toml`. Update `docs/cli.md`, `docs/precision.md`,
   `docs/index.md`, `integrations/odtrta/README.md` and the checkpoint tools.
9. **Give mono-forward the callbacks.** A separate job and the largest gain:
   `MonoForwardTrainer` calls the same hooks and its inline copies of the
   terminal, metrics and dynamics logging are deleted.

Later, when someone needs it: the DDP strategy object and the rank split of the
data stream (Section 4).

---

## 7. Parity checks, cheapest first

What Lightning does without being asked, and so what the owned loop can
silently get wrong. Order of events was read from the installed 2.6.1 source
(`plugins/precision/precision.py:76-94`, `plugins/precision/amp.py:79-88`,
`loops/optimization/automatic.py:220`, `loops/training_epoch_loop.py:447`).

1. **Batch on the device.** Lightning moves every batch; the module does not.
2. **Modes.** `train()` for training; `eval()` and `torch.inference_mode()` for
   validation; back to `train()` after. The module's own hooks switch a
   schedule-free optimizer between `train()` and `eval()` and must still fire.
3. **Loss scaling.** The loss is divided by the accumulation factor before
   backward. `training_step` returns the undivided loss.
4. **Hook order after backward.** Callbacks' `on_after_backward` run before the
   module's. The governor measures gradients in the callback, and the module's
   hook then modifies them for Prismatic routers; the order decides what the
   governor sees.
5. **Hook order before the step.** Unscale (fp16), then
   `on_before_optimizer_step`, then clip, then step. Callbacks see unscaled,
   unclipped gradients.
6. **Scheduler.** One `scheduler.step()` per optimizer step.
7. **`global_step`.** Optimizer steps, not batches. Equal to the reference run
   at every logged row.
8. **Save before validate.** On a shared boundary `ModelCheckpoint` saves in
   `on_train_batch_end`, before validation runs.
9. **Validation size and averaging.** `16384 // batch_size` batches; the mean
   is weighted by batch size; a run that scored nothing logs nothing.
10. **`cudnn.benchmark = True`** and `detect_anomaly` when its feature flag is
    on.
11. **Exceptions.** `on_exception` hooks run, then the exception propagates;
    `teardown` always runs.
12. **Same seed, same curve.** With the reference run's seed, the loss matches
    step for step until floating-point drift. A different batch order is not
    drift: the prefetch lead is gone, so check whether any data-side random
    draw depended on it.
13. **Resume.** Save at step N, resume, and compare steps N+1 to N+k against an
    uninterrupted run: loss, learning rate, governor tier, dataset position,
    `num_tokens`, and the schedule-free average.
14. **fp16.** A `16-mixed` run reaches the reference loss and the scaler state
    survives a resume.
15. **Stop.** Ctrl+C mid-training and mid-validation exits 130. `docker stop`
    exits 143. Both run `graceful_shutdown`.
16. **Speed and memory.** Step time and peak VRAM no worse than the reference.

Tests to rewrite or retire: `tests/callbacks/test_lightning.py` (1,713 lines),
`tests/trainers/test_shutdown.py`, `test_precision.py`, `test_runtime.py`,
`test_registry.py`, `tests/test_registry.py`, `tests/governors/test_registry.py`,
`tests/policies/test_engagement.py`. 2,354 lines in all.

---

## 8. Open questions

1. Does anything read the `CSVLogger` output under `logs/model/`? The
   `metrics.csv` that `praxis/pillars/runs.py` reads is written by
   `praxis/logging/metrics_logger.py`, not by Lightning. No reader of the
   Lightning file was found; confirm before deleting the fallback.
2. Has a multi-GPU run ever been made? If it has, Section 4.3 is wrong about
   the data stream and the reason should be written down here.
3. Does the optimizer step compile cleanly once Lightning's closure is gone
   (Section 3, item 4), and is there any speed in it?
4. Should the wandb integration keep exposing a logger object with
   `log_metrics` and `log_hyperparams`, or call `wandb.log` from a callback?
5. Do the tracked `experiments/*.yml` files (formatter-generated) name
   Lightning anywhere that the formatter would need to change?
6. Is step 9 worth doing before step 8? Sharing callbacks with mono-forward is
   the gain that does not depend on removing the dependency at all.

---

## 9. Inventory

### Callbacks

| File (`praxis/callbacks/lightning/`) | Hooks | Trainer attributes |
|---|---|---|
| `accumulation.py` | `on_train_batch_end` | `accumulate_grad_batches` (deleted in step 6) |
| `brier_lm.py` | `on_validation_end` | `callback_metrics` |
| `compute_profiler.py` | `on_train_start`, `on_train_batch_start`, `on_before_optimizer_step`, `on_train_batch_end`, `on_train_end` | `global_step`, `is_global_zero` |
| `dynamics.py` | `on_before_optimizer_step`, `on_train_end` | `global_step` |
| `engagement_live.py` | `on_train_batch_end` | `callback_metrics` |
| `evaluation.py` | `on_validation_end`, state | `global_step`, `logger` |
| `generation_queue.py` | `on_train_start`, `on_train_batch_end` | none |
| `governor.py` | `on_train_start`, `on_train_epoch_start`, `on_train_batch_start`, `on_after_backward`, `on_before_optimizer_step`, `on_train_batch_end`, state | `accumulate_grad_batches`, `val_check_batch`, `fit_loop` internals, `world_size` |
| `harmonic_weight_rl.py` | `on_train_batch_end` | `callback_metrics`, `optimizers` |
| `host_memory.py` | `on_fit_start`, `on_train_batch_end`, `on_train_end`, `on_exception` | `global_step`, `is_global_zero` |
| `memory_profiler.py` | `on_train_batch_start`, `on_train_batch_end`, `on_train_end` | `global_step`, `is_global_zero` |
| `metrics.py` | `on_train_batch_end`, `on_validation_end`, `on_train_end` | `callback_metrics`, `global_step` |
| `orchestration.py` | `on_fit_start`, `on_train_batch_end`, `on_fit_end`, `teardown` | `local_rank` |
| `paper.py` | `on_train_start`, `on_train_batch_end` | `global_rank`, `global_step` |
| `rlct.py` | `on_train_batch_end` | `global_step`; uses `module._handle_batch_format` |
| `seq_probe.py` | `on_train_start`, `on_train_batch_start`, `on_before_optimizer_step`, state | none |
| `signal_handler.py` | `on_fit_start`, `on_train_batch_start`, `on_before_optimizer_step`, `on_train_batch_end`, `on_validation_start`, `on_validation_batch_start`, `on_train_end`, `on_fit_end`, `on_exception` | `should_stop`, `callbacks`, `datamodule`, plus the stop knobs |
| `snapshot_pump.py` | `on_fit_start`, `on_train_batch_end`, `on_validation_end`, `on_fit_end`, `on_exception` | none |
| `spider.py` | `on_train_batch_end` | none |
| `stall_watchdog.py` | `on_fit_start`, `on_train_batch_start`, `on_train_batch_end`, `on_validation_batch_start`, `on_train_end`, `on_exception` | `global_step`, `is_global_zero` |
| `terminal.py` | `on_fit_start`, `on_train_batch_start`, `on_train_batch_end`, `on_validation_start`, `on_validation_batch_end`, `on_validation_end`, `on_fit_end`, `on_exception`, checkpoint hooks | `global_step`, `callback_metrics`, `accumulate_grad_batches`, rank and node attributes |
| `integrations/odtrta/callback.py` | `on_train_start`, `on_train_batch_end`, `on_validation_batch_end`, `on_validation_epoch_end`, `teardown` | `global_step`, `sanity_checking` |

"state" means the callback defines `state_dict` and `load_state_dict`.

### Other Lightning imports

- `praxis/trainers/backpropagation.py:9` - `LightningModule`
- `praxis/data/datamodule.py:6` - `LightningDataModule`
- `praxis/callbacks/builder.py:40` - `ModelCheckpoint`
- `praxis/trainers/lightning_trainer.py` - `Trainer`, `CSVLogger`,
  `TQDMProgressBar`, the seed helpers, `disable_possible_user_warnings`
- `praxis/trainers/trainer.py:30` - `Trainer`
- `praxis/trainers/progress.py:54` - `TQDMProgressBar`
- `integrations/wandb/main.py:192` - `WandbLogger`
- `tests/trainers/test_shutdown.py:52` and `:63` - `SIGTERMException`

### Text that names Lightning

`docs/cli.md`, `docs/precision.md`, `docs/index.md`,
`integrations/odtrta/README.md`, `integrations/wandb/pyproject.toml`,
`next/model_sharing.md`, and comments in `praxis/governors/`,
`praxis/trainers/precision.py`, `praxis/trainers/setup.py`,
`praxis/data/batch_schedule.py`, `tools/render_web.py` and
`tools/render_dashboard_webp.py`.

---

## Sources

Not fetched again on 2026-12-09; the PyTorch facts in Section 4.1 are from
these pages as known, and the Lightning facts in Section 7 are from the
installed source.

- PyTorch, Distributed Data Parallel design note:
  https://pytorch.org/docs/stable/notes/ddp.html
- PyTorch, `DistributedDataParallel`:
  https://pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html
- PyTorch, `torch.distributed`: https://pytorch.org/docs/stable/distributed.html
- PyTorch, `torchrun`: https://pytorch.org/docs/stable/elastic/run.html
- Lightning Fabric: https://lightning.ai/docs/fabric/stable/
- Hugging Face Accelerate: https://huggingface.co/docs/accelerate
- Lightning 2.6.1 source, under
  `.venv/lib/python3.14/site-packages/lightning/pytorch/`.
