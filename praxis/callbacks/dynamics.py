"""Callback to integrate with DynamicsLogger."""

import traceback

from praxis.callbacks.base import Callback
from praxis.logging.dynamics_logger import DynamicsLogger
from praxis.metrics import extract_layer_dynamics

# Diagnostics that have already reported a failure, keyed by source and error.
# A metric extractor runs every logging step, so an unguarded print repeats the
# same line for the life of the run - which is how a broken diagnostic hides in
# plain sight: it looks like noise rather than like something that started.
_REPORTED: set = set()


def _report(source: str, error: Exception) -> None:
    """Say a diagnostic broke, ONCE, with the traceback.

    Swallowing is right - a chart must never kill a training run - but
    swallowing quietly is not. The first occurrence gets a full traceback so the
    cause is actionable without a repro; later identical ones are dropped so the
    log stays readable.
    """
    key = (source, type(error).__name__, str(error))
    if key in _REPORTED:
        return
    _REPORTED.add(key)
    print(
        f"[DynamicsLogger] {source} failed and its charts will be EMPTY for this "
        f"run: {type(error).__name__}: {error}\n"
        + "".join(traceback.format_exception(error)).rstrip()
    )


class DynamicsLoggerCallback(Callback):
    """Logs gradient dynamics to DynamicsLogger.

    Logs two categories of dynamics:
      1. **Universal** (always available): per-layer gradient norms, variance,
         and update-to-weight ratios for every decoder layer.
      2. **Expert** (router-dependent): per-expert gradient norms and variance
         from Prismatic/SMEAR routers, when present.

    Args:
        run_dir: Directory for the current run (e.g., "build/runs/83492c812")
        num_experts: Number of experts in router (default: 0, auto-detected)
        log_freq: Log gradients every N steps (default: 10)
    """

    def __init__(
        self,
        run_dir: str,
        num_experts: int = 0,
        log_freq: int = 10,
    ):
        super().__init__()
        self.dynamics_logger = DynamicsLogger(run_dir, num_experts=num_experts)
        self.log_freq = log_freq
        self._success_count = 0
        self._failure_logged = False
        # Per-step gradient-clip accumulators (drained every log_freq). Tracked
        # every step so a spike that clips between logged steps still counts -
        # the whole reason a sampled norm is a poor clip diagnostic.
        self._clip_norm_max = 0.0
        self._clip_hits = 0
        self._clip_severity_sum = 0.0
        self._clip_enabled_steps = 0
        print(
            f"[DynamicsLogger] Initialized: logging every {log_freq} steps to {self.dynamics_logger.filepath}"
        )

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        """Log gradient dynamics before optimizer step.

        Timing is critical: gradients are accumulated and ready, but not yet
        applied or zeroed. Works correctly with gradient accumulation.
        """
        try:
            # Every step, before the log-frequency gate: the gradients here are
            # pre-clip (the trainer clips after this hook), so this is where clip
            # behavior is observable. Accumulating every step is what lets the
            # interval-max norm and clip rate catch spikes between logged steps.
            self._accumulate_clip_stats(optimizer, trainer)

            if trainer.global_step % self.log_freq != 0:
                return

            model = self._unwrap_model(pl_module)
            if model is None:
                return

            dynamics = {}

            # Universal dynamics: per-layer gradient flow (always available)
            dynamics.update(self._extract_layer_dynamics(model, optimizer))

            # Optimizer-state telemetry (lr, update size, momentum/grad cosine,
            # Adam SNR + second moment, schedule-free spread + gate).
            dynamics.update(self._extract_optimizer_dynamics(optimizer))

            # Gradient-clip behavior accumulated since the last log: interval-max
            # pre-clip norm + the fraction of steps that actually clipped.
            dynamics.update(self._drain_clip_stats())

            # Expert dynamics: per-expert gradients (only when routers exist)
            dynamics.update(self._extract_expert_dynamics(model))

            # Classifier-specific diagnostics (harmonic field, crystal
            # centers, etc.). Each BaseClassifier may opt in via
            # training_metrics().
            dynamics.update(self._extract_classifier_dynamics(model))

            # Titans memory diagnostics (surprise), averaged across layers.
            dynamics.update(self._extract_memory_dynamics(model))

            # Sorting-slot positional field (bias norm, decay length, modulation
            # depth). Empty unless sorting_type names a learnable field.
            dynamics.update(self._extract_sorting_dynamics(model))

            # MTP harmonic-field diagnostics (vear bank's Serpent spectrum).
            dynamics.update(self._extract_mtp_dynamics(model))

            # Arc per-depth bias specialization, averaged across Arc modules.
            dynamics.update(self._extract_arc_dynamics(model))

            # Non-Arc attention mechanisms (SSOG's Gaussian field, today) have
            # no loss hook either and opt in via training_metrics().
            dynamics.update(self._extract_attention_dynamics(model))

            # Feedforward diagnostics (capsule routing), same opt-in.
            dynamics.update(self._extract_dense_dynamics(model))

            # Activation diagnostics (e.g. Servant's chirp coupling), averaged
            # across activation modules. Empty unless the activation opts in.
            dynamics.update(self._extract_activation_dynamics(model))

            # Loss-owning encoder diagnostics (e.g. CALM: latent stats, KL β,
            # energy loss). Encoders opt in via training_metrics().
            dynamics.update(self._extract_encoder_dynamics(model))

            # Vision: the fusion gate, attention on images, the encoder's own
            # loss and the image-gain probe. Empty without --vision-type.
            dynamics.update(self._extract_vision_dynamics(model))

            # Every registered objective's own diagnostics, criterion and
            # regularizers alike (HALO: gamma, shell radius, abstain rate;
            # isotropy: the representation probes). Each opts in via
            # training_metrics().
            dynamics.update(self._extract_loss_dynamics(model))

            # Sequence-length curriculum: per-arm fitted value + evidence, and
            # the sampling mix once the fit steers it. Empty unless
            # seq_curriculum=probe is armed and a window has completed.
            dynamics.update(self._extract_seq_curriculum_dynamics())

            # RLCT landscape scalars (lambda-hat + LLC mean/max/min/std),
            # stashed on the model by RLCTLandscapeCallback on its own cadence.
            dynamics.update(self._extract_rlct_dynamics(model))

            # Batch governor telemetry (noise scale, effective batch),
            # stashed by GNSBatchGovernor on its decision cadence.
            dynamics.update(self._extract_governor_dynamics(model))

            # Do the several objectives agree about the shared trunk?
            dynamics.update(self._extract_conflict_dynamics(model))

            # ...and what did the fold do about it?
            dynamics.update(self._extract_strategy_dynamics(model))

            # Do the classifier's several ARMS agree about the shared trunk?
            dynamics.update(self._extract_arm_dynamics(model))

            # Per-module compute-time attribution (coverage, dominant share),
            # stashed by ComputeProfilerCallback on its sampling cadence.
            dynamics.update(self._extract_compute_dynamics(model))

            if dynamics:
                self._success_count += 1
                if self._success_count <= 3:
                    keys = sorted(dynamics.keys())[:8]
                    suffix = "..." if len(dynamics) > 8 else ""
                    print(
                        f"[DynamicsLogger] Logged {len(dynamics)} metrics at step {trainer.global_step}: {keys}{suffix}"
                    )
                self.dynamics_logger.log(step=trainer.global_step, dynamics=dynamics)
            elif not self._failure_logged:
                print(
                    f"[DynamicsLogger] WARNING: No dynamics extracted at step {trainer.global_step}. "
                    f"Model type: {type(model).__name__}, "
                    f"has decoder: {hasattr(model, 'decoder')}"
                )
                self._failure_logged = True

        except Exception as e:
            print(f"[DynamicsLogger] Error at step {trainer.global_step}: {e}")
            import traceback

            traceback.print_exc()

    def _unwrap_model(self, pl_module):
        """Return the inner model that holds the actual decoder/locals."""
        return getattr(pl_module, "model", pl_module)

    @staticmethod
    def _grad_global_norm(optimizer):
        """Pre-clip global gradient L2 norm over all optimized params - the
        exact quantity ``gradient_clip_val`` (norm mode) is compared against.
        Returns ``None`` if no gradients are present."""
        actual = optimizer
        while hasattr(actual, "optimizer") and actual.optimizer is not actual:
            actual = actual.optimizer
        pgs = getattr(actual, "param_groups", None)
        if not pgs:
            return None
        s = 0.0
        seen = False
        for group in pgs:
            for p in group["params"]:
                if p.grad is not None:
                    s += float((p.grad * p.grad).sum())
                    seen = True
        return s**0.5 if seen else None

    def _accumulate_clip_stats(self, optimizer, trainer):
        """Every-step tally feeding the interval-max norm and clip rate. Counts
        a step as 'clipped' when the pre-clip norm exceeds the trainer's active
        threshold; clip-rate steps are only tallied when clipping is enabled, so
        a trainer with clipping off (threshold None) emits no misleading rate."""
        norm = self._grad_global_norm(optimizer)
        if norm is None:
            return
        if norm > self._clip_norm_max:
            self._clip_norm_max = norm
        threshold = getattr(trainer, "gradient_clip_val", None)
        if threshold:  # not None and > 0
            self._clip_enabled_steps += 1
            if norm > threshold:
                self._clip_hits += 1
                # Severity = the fraction of the gradient magnitude this step's
                # clip shaved off (1 - threshold/norm). Norm-mode clipping
                # rescales every param by the same factor, so there is no
                # per-parameter fraction to measure - this is the meaningful
                # 'how hard did it bite' signal, real-valued instead of the
                # binary hit the rate counts.
                self._clip_severity_sum += 1.0 - threshold / norm

    def _drain_clip_stats(self) -> dict:
        """Emit the accumulated clip stats and reset for the next interval."""
        out = {}
        if self._clip_norm_max > 0.0:
            out["opt_grad_norm"] = self._clip_norm_max
        if self._clip_enabled_steps > 0:
            out["opt_clip_rate"] = self._clip_hits / self._clip_enabled_steps
            # Averaged over every enabled step (non-clipping steps contribute 0),
            # so this is continuous - no quantization from the small window the
            # binary rate suffers - and weights by how much each step overshot.
            out["opt_clip_intensity"] = (
                self._clip_severity_sum / self._clip_enabled_steps
            )
        self._clip_norm_max = 0.0
        self._clip_hits = 0
        self._clip_severity_sum = 0.0
        self._clip_enabled_steps = 0
        return out

    def _extract_layer_dynamics(self, model, optimizer) -> dict:
        """Extract universal per-layer gradient dynamics from decoder layers.

        Delegates per-layer computation to
        :func:`~praxis.metrics.extract_layer_dynamics` and prefixes the
        returned keys with ``layer_{idx}_``.
        """
        if not hasattr(model, "decoder") or not hasattr(model.decoder, "locals"):
            return {}

        # Get learning rate from optimizer
        lr = 1.0
        actual_opt = optimizer
        # Unwrap pytorch-optimizer wrappers
        while (
            hasattr(actual_opt, "optimizer") and actual_opt.optimizer is not actual_opt
        ):
            actual_opt = actual_opt.optimizer
        if hasattr(actual_opt, "param_groups") and actual_opt.param_groups:
            lr = actual_opt.param_groups[0].get("lr", 1.0)

        dynamics = {}
        for layer_idx, layer in enumerate(model.decoder.locals):
            layer_dyn = extract_layer_dynamics(layer, lr)
            if layer_dyn is not None:
                for key, value in layer_dyn.items():
                    dynamics[f"layer_{layer_idx}_{key}"] = value

        return dynamics

    def _extract_optimizer_dynamics(self, optimizer) -> dict:
        """Optimizer-state telemetry; owns its computation + chart hints in
        :mod:`praxis.metrics.optimizer`. Wrapped so a buggy read can't take
        down dynamics logging."""
        try:
            from praxis.metrics.optimizer import extract_optimizer_dynamics

            return extract_optimizer_dynamics(optimizer)
        except Exception as e:
            print(f"[DynamicsLogger] optimizer dynamics failed: {e}")
            return {}

    def _extract_expert_dynamics(self, model) -> dict:
        """Extract per-expert gradient dynamics from routers (Prismatic/SMEAR).

        Only produces data when decoder layers have routers with
        log_gradient_dynamics() method.
        """
        if not hasattr(model, "decoder") or not hasattr(model.decoder, "locals"):
            return {}

        all_dynamics = {}
        for layer_idx, layer in enumerate(model.decoder.locals):
            if not hasattr(layer, "router"):
                continue

            router = layer.router
            if not hasattr(router, "log_gradient_dynamics"):
                continue

            dynamics = router.log_gradient_dynamics()
            if dynamics:
                for key, value in dynamics.items():
                    all_dynamics[f"layer_{layer_idx}_{key}"] = value

        return all_dynamics

    def _extract_classifier_dynamics(self, model) -> dict:
        """Delegate to the classifier's own diagnostics.

        Classifiers opt in by overriding ``BaseClassifier.training_metrics``;
        we wrap the call in a try/except so a buggy metric in one classifier
        doesn't kill the whole dynamics log.
        """
        classifier = getattr(model, "classifier", None)
        if classifier is None:
            return {}
        try:
            return classifier.training_metrics()
        except Exception as e:
            _report("classifier.training_metrics()", e)
            return {}

    def _extract_mtp_dynamics(self, model) -> dict:
        """Harmonic-field diagnostics from a vear MTP bank (Serpent spectrum).
        Empty for other/no MTP; wrapped so a bad metric can't kill the log."""
        mtp = getattr(model, "mtp", None)
        if mtp is None or not hasattr(mtp, "training_metrics"):
            return {}
        try:
            return mtp.training_metrics()
        except Exception as e:
            _report("mtp.training_metrics()", e)
            return {}

    def _extract_sorting_dynamics(self, model) -> dict:
        """Delegate to the decoder's sorting slot (``decoder.order``).

        Only the learnable positional fields (``decay_bias``,
        ``amplitude_field``) opt in via ``training_metrics()``; ``none`` and the
        stateless sorts have none, so this is empty for them. Without it the
        slot is invisible - which is how a zero-init field can grow into a real
        term with nothing on the dashboard to show for it.
        """
        decoder = getattr(model, "decoder", None)
        order = getattr(decoder, "order", None) if decoder is not None else None
        if order is None or not hasattr(order, "training_metrics"):
            return {}
        try:
            return order.training_metrics()
        except Exception as e:
            _report("order.training_metrics()", e)
            return {}

    def _extract_encoder_dynamics(self, model) -> dict:
        """Delegate to a loss-owning encoder's own diagnostics (e.g. CALM).

        Encoders opt in via ``training_metrics()`` (with chart hints declared
        as a ``metric_descriptions`` class attr). Guard against
        ``model.encoder = False`` (the no-encoder sentinel set in modeling.py).
        """
        encoder = getattr(model, "encoder", None)
        if not encoder or not hasattr(encoder, "training_metrics"):
            return {}
        try:
            return encoder.training_metrics()
        except Exception as e:
            _report("encoder.training_metrics()", e)
            return {}

    def _extract_vision_dynamics(self, model) -> dict:
        """The vision module's own readings (praxis/vision/module.py)."""
        core = getattr(model, "_orig_mod", model)
        vision = getattr(core, "vision", None)
        if vision is None:
            return {}
        try:
            return vision.training_metrics()
        except Exception as e:
            _report("vision.training_metrics()", e)
            return {}

    def _extract_seq_curriculum_dynamics(self) -> dict:
        """Sequence-length curriculum telemetry (class-level state, not a model
        module): per-multiplier sampling probability, plus the fitted arm values
        and their t-statistics. Empty unless the probe curriculum is armed."""
        try:
            from praxis.data.seq_probe import SequenceProbe

            return SequenceProbe.metrics()
        except Exception as e:
            print(f"[DynamicsLogger] seq curriculum metrics failed: {e}")
            return {}

    def _extract_rlct_dynamics(self, model) -> dict:
        """Drain the RLCT landscape scalars stashed by RLCTLandscapeCallback.

        The probe runs on its own (slow) cadence and stashes the latest scalars
        on the uncompiled model; we re-log the standing value each dynamics tick
        so the chart is a continuous step function between probes (honest: the
        metric only refreshes every ``period`` steps).
        """
        core = getattr(model, "_orig_mod", model)
        metrics = getattr(core, "_rlct_metrics", None)
        if not isinstance(metrics, dict):
            return {}
        return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}

    def _extract_compute_dynamics(self, model) -> dict:
        """Drain the compute-profiler scalars stashed by ComputeProfilerCallback.

        The profiler samples one step in ``interval`` and EMA-smooths across
        samples; we re-log the standing value each dynamics tick, same as the
        RLCT stash. Empty until the first profiled step lands (and always under
        torch.compile, where the profiler installs nothing).
        """
        core = getattr(model, "_orig_mod", model)
        metrics = getattr(core, "_compute_metrics", None)
        if not isinstance(metrics, dict):
            return {}
        return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}

    def _extract_conflict_dynamics(self, model) -> dict:
        """Drain the objective-conflict cosines stashed by the model.

        The sampler measures one step in its own interval and holds the
        standing value in between, so re-logging it each dynamics tick draws a
        step curve rather than a sparse one. Empty until the first sampled step
        lands, and always under torch.compile (Dynamo cannot trace the
        per-objective autograd.grad, so the sampler installs nothing there).
        """
        core = getattr(model, "_orig_mod", model)
        metrics = getattr(core, "_conflict_metrics", None)
        if not isinstance(metrics, dict):
            return {}
        return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}

    def _extract_strategy_dynamics(self, model) -> dict:
        """Drain the loss-blend weights stashed by the combination strategy.

        Empty for a strategy that reports none (``naive`` and friends), and
        until the first weighted fold lands.
        """
        core = getattr(model, "_orig_mod", model)
        metrics = getattr(core, "_strategy_metrics", None)
        if not isinstance(metrics, dict):
            return {}
        return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}

    def _extract_arm_dynamics(self, model) -> dict:
        """Drain the per-arm Jacobian diagnostics stashed by the model.

        ObjectiveConflict compares loss TERMS; this compares the classifier's
        arms, which are not loss terms - one cross-entropy reaches all of them
        through the gate's mixture. Sampled on the classifier's own interval and held
        between samples, like the other stashes. Empty under torch.compile.
        """
        core = getattr(model, "_orig_mod", model)
        metrics = getattr(core, "_arm_metrics", None)
        if not isinstance(metrics, dict):
            return {}
        return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}

    def _extract_governor_dynamics(self, model) -> dict:
        """Drain the batch-governor scalars stashed by GNSBatchGovernor.

        The governor decides (and syncs) on its own cadence; we re-log the
        standing values each dynamics tick, same as the RLCT stash.
        """
        core = getattr(model, "_orig_mod", model)
        metrics = getattr(core, "_governor_metrics", None)
        if not isinstance(metrics, dict):
            return {}
        return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}

    def _extract_loss_dynamics(self, model) -> dict:
        """Every objective's own diagnostics (HALO's geometry, the
        regularizers' representation probes, ...).

        Each term opts in via ``training_metrics()`` (chart hints declared as
        a ``metric_descriptions`` class attr); collected per term so a buggy
        metric costs its own card rather than the whole dynamics log.
        """
        criterion = getattr(model, "criterion", None)
        if criterion is None or not hasattr(criterion, "terms"):
            return {}
        out: dict = {}
        for name, term in criterion.terms():
            fn = getattr(term, "training_metrics", None)
            if fn is None:
                continue
            try:
                out.update(fn() or {})
            except Exception as e:
                _report(f"criterion.{name} training_metrics()", e)
        return out

    def _extract_arc_dynamics(self, model) -> dict:
        """Collect Arc per-depth specialization, averaged across Arc modules.

        ArcAttention/ArcGLU opt in via ``training_metrics()``; wrapped in
        try/except so one bad metric doesn't kill the dynamics log.
        """
        from praxis.metrics.specialization import collect_arc_metrics

        try:
            return collect_arc_metrics(model)
        except Exception as e:
            print(f"[DynamicsLogger] arc training_metrics failed: {e}")
            return {}

    def _extract_attention_dynamics(self, model) -> dict:
        """Collect non-Arc attention diagnostics, averaged across modules.

        Arc has its own extractor above; this reaches every other mechanism
        that opts in via ``training_metrics()`` (SSOG's field geometry).
        Wrapped in try/except so one bad metric cannot kill the dynamics log.
        """
        from praxis.metrics.specialization import collect_attention_metrics

        try:
            return collect_attention_metrics(model)
        except Exception as e:
            print(f"[DynamicsLogger] attention training_metrics failed: {e}")
            return {}

    def _extract_dense_dynamics(self, model) -> dict:
        """Collect feedforward diagnostics (per layer where declared); wrapped
        in try/except so one bad metric cannot kill the dynamics log."""
        from praxis.metrics.specialization import collect_dense_metrics

        try:
            return collect_dense_metrics(model)
        except Exception as e:
            print(f"[DynamicsLogger] dense training_metrics failed: {e}")
            return {}

    def _extract_activation_dynamics(self, model) -> dict:
        """Collect activation diagnostics, averaged across activation modules.

        Activations have no loss hook, so they opt in via ``training_metrics()``
        and are reached by a module walk; wrapped in try/except so one bad
        metric doesn't kill the dynamics log.
        """
        from praxis.metrics.specialization import collect_activation_metrics

        try:
            return collect_activation_metrics(model)
        except Exception as e:
            print(f"[DynamicsLogger] activation training_metrics failed: {e}")
            return {}

    def _extract_memory_dynamics(self, model) -> dict:
        """Collect Titans memory diagnostics, averaged across memory layers.

        Memory modules opt in via ``MemorySurfacing.training_metrics``; wrapped
        in try/except so one bad metric doesn't kill the dynamics log.
        """
        from praxis.memory.surfacings import MemoryBase

        try:
            return MemoryBase.collect_training_metrics(model)
        except Exception as e:
            print(f"[DynamicsLogger] memory training_metrics failed: {e}")
            return {}

    def on_train_end(self, trainer, pl_module):
        """Close logger on training end."""
        self.dynamics_logger.close()
