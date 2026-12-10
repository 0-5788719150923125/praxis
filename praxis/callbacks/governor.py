"""Training-loop wiring for the gradient-noise-scale batch governor.

Replaces the trainer's static accumulation factor when ``governor: gns_batch``
is set.
The governed quantity is the EFFECTIVE BATCH in rows per optimizer step,
tracking the measured gradient noise scale (``praxis/governors/gns.py``);
``praxis/data/batch_schedule.py`` factorizes it into rows-per-microbatch and an
accumulation factor. ``target_batch_size`` is the ceiling on the effective batch,
``batch_size`` the ceiling on one microbatch - neither is a floor.

Timing contract with the training loop (``praxis.trainers.trainer``):

* ``on_after_backward`` fires once per microbatch. After the FIRST microbatch,
  ``.grad`` holds exactly that microbatch's gradient scaled by 1/K, because
  the loop divides each microbatch loss by the cycle's accumulation factor. We
  record its squared norm and undo the scaling (x K^2) at estimation time.
* ``on_before_optimizer_step`` fires once per completed cycle, pre-clip, which
  is exactly the accumulated gradient the estimator wants.
* The loop reads ``accumulate_grad_batches`` when a cycle opens, so a factor
  committed in ``on_train_batch_end`` after a step governs the next cycle in
  full: every cycle is full-length and uniformly scaled.

The accumulation factor is the minimum the ceiling requires, EXCEPT on the
measuring windows that buy the estimator its second point (see
``MEASURE_EVERY``). The measuring flag commits together with a tier change,
because it moves the factor too.

Row counts feeding the estimator are read from the batches that actually
arrived, never from the plan: the plan is shared state the data pipeline may lag
on, and a two-point estimate built from assumed batch sizes would be silently
wrong rather than merely stale.

Distributed: with multiple ranks the first-microbatch gradient is rank-local
while the accumulated one is all-reduced, so the two-point pair is inconsistent.
The governor logs a warning and holds the initial batch.
"""

import math
from typing import Any, Dict, Optional, Tuple

import torch

from praxis.callbacks.base import Callback
from praxis.data.batch_schedule import (
    MIN_MICRO_BATCHES,
    BatchPlan,
    BatchSchedule,
    plan_cycle,
)
from praxis.governors.gns import BatchTierController, GradientNoiseEstimator


def _batch_rows(batch) -> Optional[int]:
    """Row count of a produced batch, whatever container the pipeline used."""
    if torch.is_tensor(batch):
        return int(batch.size(0))
    if isinstance(batch, dict):
        ids = batch.get("input_ids")
        if torch.is_tensor(ids):
            return int(ids.size(0))
    if isinstance(batch, (list, tuple)) and batch:
        return _batch_rows(batch[0])
    return None


class GNSBatchGovernor(Callback):
    """Governs the effective batch (rows/step) from the gradient noise scale."""

    # Optimizer steps between tier decisions. Each decision is the one host
    # sync (.item()) the governor performs; per-step work stays on device.
    decide_every = 16

    # Decision windows between MEASURING windows, when measuring is not free.
    #
    # The two-point estimator needs a step split into at least two microbatches.
    # Above the row ceiling that split is forced by memory anyway, so every step
    # measures at no cost. At or below the ceiling it is not: splitting a 4-row
    # batch into 2x2 runs two forwards where one would do, doubling step cost
    # for identical data. Paying that on every step is the wrong trade, because
    # the measurement is CONSUMED once per `decide_every` steps - 15 of every 16
    # splits bought nothing the controller reads.
    #
    # One measuring window in four keeps the estimator fed (16 observations per
    # measuring window against `min_updates=8` and an ~20-observation EMA
    # memory) while cutting the tax from 100% of small-batch steps to 25%. The
    # cost is staleness: with the batch below the ceiling, a change in B_noise
    # is seen up to three windows late. B_noise tracks the loss, which does not
    # move that fast.
    MEASURE_EVERY = 4

    def __init__(
        self,
        batch_size: int,
        target_batch_size: int,
        sequence_multiplier_tiers=(),
    ) -> None:
        super().__init__()
        # Rows per microbatch, at most. Sized to what the GPU holds; it no
        # longer bounds the governed range in either direction.
        self.row_ceiling = max(1, int(batch_size))
        self.controller = BatchTierController(max_rows=int(target_batch_size))
        self.estimator = GradientNoiseEstimator()
        # Start where one microbatch fills the ceiling: the smallest effective
        # batch that still uses the whole GPU per forward, given the
        # estimator's two-microbatch minimum. Below this the step simply has
        # fewer rows to spend, so utilization must fall - that is inherent, not
        # a policy. Starting here preserves the pre-governor step-0 behaviour
        # while leaving the range open in both directions.
        self._rows = self.controller.clamp(self.row_ceiling * MIN_MICRO_BATCHES)
        # Whether the current window splits its steps for the estimator. True to
        # start: the initial batch is two full microbatches, so the split is
        # forced by memory and the measurement is free.
        self._measuring = True
        self._windows = 0
        self._pending: Optional[Tuple[int, bool]] = None
        self._steps = 0
        self._micro_count = 0
        self._micro_rows: Optional[int] = None  # observed rows, microbatch 1
        self._cycle_rows = 0  # observed rows accumulated this cycle
        self._small_sq: Optional[torch.Tensor] = None
        self._stepped = False
        self._distributed = False
        # Delivered-rows mean over the decision window; the controller
        # regulates against this rather than the requested target.
        self._delivered_sum = 0.0
        self._delivered_n = 0
        BatchSchedule.enable(
            row_ceiling=self.row_ceiling,
            effective_rows=self._rows,
            tiers=sequence_multiplier_tiers,
            min_micro=self._min_micro(self._measuring),
        )
        plan = self._plan(self._rows, self._measuring)
        print(
            f"[Governor] gns_batch: effective batch in "
            f"[{self.controller.min_rows}, {self.controller.max_rows}] rows, "
            f"microbatch <= {self.row_ceiling} rows; starting at "
            f"{self._rows} rows ({plan.accum} x {plan.micro_rows}). Below "
            f"{self.row_ceiling * MIN_MICRO_BATCHES} rows a step fits in one "
            f"microbatch, so it splits only on 1 window in "
            f"{self.MEASURE_EVERY} to sample the noise scale."
        )

    # ── plan shape ────────────────────────────────────────────────────────

    @staticmethod
    def _min_micro(measuring: bool) -> int:
        """Microbatches per step, minimum, for a measuring / exploiting window.

        1 when not measuring: the ONLY reason to split a step that already fits
        in one microbatch is the estimator's second point.
        """
        return MIN_MICRO_BATCHES if measuring else 1

    def _plan(self, rows: int, measuring: bool) -> BatchPlan:
        return plan_cycle(
            rows, self.row_ceiling, min_micro_batches=self._min_micro(measuring)
        )

    def _split_is_free(self, rows: int) -> bool:
        """True when the ceiling forces >= 2 microbatches regardless.

        There the second measurement point costs nothing, so the governor never
        stops measuring - the duty cycle exists only for the regime where the
        split is the sole reason the step is divided at all.
        """
        return math.ceil(rows / self.row_ceiling) >= MIN_MICRO_BATCHES

    def _should_measure(self, rows: int) -> bool:
        return self._split_is_free(rows) or self._windows % self.MEASURE_EVERY == 0

    # ── lifecycle ─────────────────────────────────────────────────────────

    def on_train_start(self, trainer, pl_module) -> None:
        self._distributed = getattr(trainer, "world_size", 1) > 1
        if self._distributed:
            print(
                "[Governor] world_size > 1: two-point estimator pairs are "
                "rank-inconsistent; holding the initial batch."
            )
        self._publish(trainer)
        self._reset_cycle()
        self._stash(pl_module, noise_scale=None)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        # A new pass over a finite stream: a stale partial cycle must not pair
        # a first-microbatch norm with the wrong accumulated gradient.
        self._reset_cycle()
        self._stepped = False

    def _reset_cycle(self) -> None:
        self._micro_count = 0
        self._micro_rows = None
        self._cycle_rows = 0
        self._small_sq = None

    def _publish(self, trainer) -> None:
        """Push the governed row count into the shared plan and the trainer.

        Both sides read from the same factorization, so the accumulation factor
        the trainer steps on and the microbatch rows the data pipeline builds can
        never disagree about how many rows a step contains.
        """
        BatchSchedule.set_effective_rows(
            self._rows, min_micro=self._min_micro(self._measuring)
        )
        BatchSchedule.restart_cycle()
        trainer.accumulate_grad_batches = self._plan(self._rows, self._measuring).accum

    # ── measurement ───────────────────────────────────────────────────────

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        """Record the rows this microbatch actually carries.

        The estimator's ``b_small``/``b_big`` must be true row counts. Reading
        them here rather than assuming the plan's value keeps the estimate
        correct even when the data pipeline is a cycle behind (a forked worker).

        Also the one place that knows a produced microbatch has become a
        trained one, so it advances the schedule's consumption pointer - see
        ``BatchSchedule.consume``. Every telemetry reader downstream then sees
        the shape of THIS batch instead of the one the fetcher already built.
        """
        BatchSchedule.consume()
        rows = _batch_rows(batch)
        if rows is None:
            return
        if self._micro_count == 0:
            self._micro_rows = rows
        self._cycle_rows += rows

    def on_after_backward(self, trainer, pl_module) -> None:
        self._micro_count += 1
        if self._micro_count == 1:
            self._small_sq = self._grad_sq_norm(pl_module)

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        k = int(trainer.accumulate_grad_batches)
        if (
            not self._distributed
            and k >= MIN_MICRO_BATCHES
            and self._small_sq is not None
            and self._micro_rows
            and self._micro_count == k  # full, regular cycle only
        ):
            big_sq = self._grad_sq_norm(pl_module)
            # Homogeneous cycles are the estimator's precondition: the two
            # points differ only in how many rows they average over, which the
            # per-cycle multiplier makes true (see batch_schedule). A cycle
            # whose rows are not a clean k-multiple of the first microbatch
            # means the pipeline changed shape mid-cycle, so skip the pair
            # rather than fold a mismatched measurement into the EMA.
            homogeneous = self._cycle_rows == self._micro_rows * k
            if big_sq is not None and homogeneous:
                # Undo the loop's 1/K loss scaling on the first microbatch.
                self.estimator.update(
                    small_sq=self._small_sq * (k * k),
                    big_sq=big_sq,
                    b_small=float(self._micro_rows),
                    b_big=float(self._cycle_rows),
                )
        if self._cycle_rows:
            self._delivered_sum += float(self._cycle_rows)
            self._delivered_n += 1
        self._stepped = True
        self._steps += 1
        if self._steps % self.decide_every == 0:
            self._windows += 1
            noise = (
                self.estimator.noise_scale() if self.estimator.ready else None
            )  # the one host sync
            desired = (
                self.controller.desired_rows(
                    self._rows, noise, measured=self._delivered_mean()
                )
                if noise is not None
                else self._rows
            )
            # The window's measuring mode is part of the plan, so a change in it
            # alone still has to be committed - it moves accum.
            measuring = self._should_measure(desired)
            self._pending = (
                (desired, measuring)
                if (desired != self._rows or measuring != self._measuring)
                else None
            )
            self._stash(pl_module, noise_scale=noise)
            self._delivered_sum = 0.0
            self._delivered_n = 0

    def _delivered_mean(self) -> Optional[float]:
        if self._delivered_n <= 0:
            return None
        return self._delivered_sum / self._delivered_n

    # ── actuation ─────────────────────────────────────────────────────────

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self._stepped:
            return
        self._stepped = False
        last_cycle_rows = self._cycle_rows
        self._reset_cycle()
        if self._pending is not None:
            self._rows, self._measuring = self._pending
            self._pending = None
            self._publish(trainer)
            self._stash(
                pl_module,
                noise_scale=self.estimator.noise_scale(),
                delivered=last_cycle_rows,
            )

    # ── internals ─────────────────────────────────────────────────────────

    @staticmethod
    def _grad_sq_norm(pl_module) -> Optional[torch.Tensor]:
        """Squared global L2 norm of all present gradients, as a 0-dim tensor
        (no host sync)."""
        grads = [p.grad for p in pl_module.parameters() if p.grad is not None]
        if not grads:
            return None
        norms = torch._foreach_norm(grads)
        stacked = torch.stack([n.to(norms[0].device) for n in norms])
        return (stacked * stacked).sum().detach()

    def _stash(
        self,
        pl_module,
        noise_scale: Optional[float],
        delivered: Optional[int] = None,
    ) -> None:
        """Publish telemetry on the core model; DynamicsLoggerCallback drains
        it on its own cadence (mirrors the RLCT stash pattern).

        ``gov_effective_batch`` reports rows that actually ran when we have a
        completed cycle to report, falling back to the target. The two differ
        when a long-sequence cycle's attention budget caps microbatch rows, and
        the chart should show the batch the optimizer saw.
        """
        model = getattr(pl_module, "model", pl_module)
        core = getattr(model, "_orig_mod", model)
        rows = delivered if delivered else self._delivered_mean()
        metrics: Dict[str, float] = {
            "gov_effective_batch": float(rows if rows else self._rows),
            "gov_target_batch": float(self._rows),
        }
        if noise_scale is not None:
            metrics["gov_noise_scale"] = float(noise_scale)
        metrics.update(BatchSchedule.metrics())
        metrics.update(self.estimator.internals())
        core._governor_metrics = metrics

    # ── resume ────────────────────────────────────────────────────────────

    def state_dict(self) -> Dict[str, Any]:
        return {
            "effective_rows": self._rows,
            "steps": self._steps,
            "windows": self._windows,
            "estimator": self.estimator.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        # Accept the pre-rows checkpoint key: older runs stored an accumulation
        # factor against the then-fixed microbatch, which is the same thing
        # expressed in units of batch_size.
        if "effective_rows" in state:
            rows = int(state["effective_rows"])
        elif "factor" in state:
            rows = int(state["factor"]) * self.row_ceiling
        else:
            rows = self._rows
        self._rows = self.controller.clamp(rows)
        self._steps = int(state.get("steps", 0))
        self._windows = int(state.get("windows", 0))
        est = state.get("estimator")
        if isinstance(est, dict):
            self.estimator.load_state_dict(est)
        # Resume MEASURING regardless of which phase the checkpoint stopped in.
        # The estimator's EMA is restored but the run's gradients are not the
        # ones it was fitted on; taking a fresh window of observations before
        # the first decision costs one window and avoids steering on a stale
        # fit. Free anyway whenever the batch sits above the ceiling.
        self._measuring = True
        BatchSchedule.set_effective_rows(
            self._rows, min_micro=self._min_micro(self._measuring)
        )
        BatchSchedule.restart_cycle()
