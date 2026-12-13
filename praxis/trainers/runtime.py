"""Trainer assembly, logging, and the fit/teardown loop."""

import os
import signal
import threading


def resolve_training_logger(cfg, run, ckpt_path):
    """Return an integration logger (e.g. wandb), or None.

    A logger receives ``log_metrics(metrics, step)`` and, if it has them,
    ``log_hyperparams(params)`` and ``finalize(status)``. The metrics every run
    keeps (``metrics.db``) are written by MetricsLoggerCallback either way.
    """
    from praxis.cli import integration_loader

    for provider in integration_loader.get_logger_providers():
        try:
            logger = provider(
                cache_dir=run.cache_dir,
                ckpt_path=ckpt_path,
                truncated_hash=run.truncated_hash,
                wandb_enabled=getattr(cfg.args, "wandb", False),
                args=cfg.args,
            )
            if logger:
                print(f"[TRAIN] Using integration logger: {type(logger).__name__}")
                return logger
        except Exception as e:
            print(f"[Warning] Logger provider failed: {e}")
    return None


def _build_trainer_params(cfg, bundle, callbacks, logger):
    """Keyword arguments for ``praxis.trainers.trainer.Trainer``.

    The Mono-Forward trainers read ``max_steps`` and ``log_every_n_steps`` from
    the same dict and ignore the rest.
    """
    from praxis.environments import EnvironmentFeatures
    from praxis.trainers.capabilities import get_trainer_capabilities

    hparams = bundle.hparams
    caps = get_trainer_capabilities(cfg.trainer_type)
    return dict(
        device=cfg.device,
        num_nodes=cfg.num_nodes,
        max_steps=cfg.max_steps,
        # Decides the dtype of the training step and therefore of the
        # gradients; the model was already built in the matching dtype.
        precision=cfg.precision_profile,
        gradient_clip_val=(
            cfg.gradient_clip_val if caps.supports_gradient_clipping else None
        ),
        accumulate_grad_batches=_accumulation_factor(cfg),
        # In optimizer steps, whatever the accumulation factor does.
        val_every=cfg.val_every,
        limit_val_batches=16384 // hparams["batch_size"],
        log_every_n_steps=10,
        benchmark=True,
        detect_anomaly=EnvironmentFeatures.is_enabled("detect_anomaly"),
        logger=logger,
        callbacks=callbacks,
    )


def _accumulation_factor(cfg) -> int:
    """Microbatches per optimizer step, to reach ``target_batch_size``.

    Counts every process: each trains ``batch_size`` rows per microbatch, so N
    processes need 1/N of the accumulation. The static factor; a batch
    governor replaces it from ``on_train_start``.
    """
    from praxis.trainers.strategy import world_size

    rows = cfg.batch_size * world_size()
    if rows >= cfg.target_batch_size:
        return 1
    return -(-cfg.target_batch_size // rows)


def assemble_trainer(
    cfg,
    run,
    bundle,
    optimizer,
    scheduler,
    tokenizer,
    ckpt_path,
    callbacks,
):
    """Create the trainer and its training module."""
    from praxis.trainers.factory import create_trainer_with_module

    logger = resolve_training_logger(cfg, run, ckpt_path)
    train_params = _build_trainer_params(cfg, bundle, callbacks, logger)

    trainer, train_model = create_trainer_with_module(
        trainer_type=cfg.trainer_type,
        model=bundle.model,
        optimizer=optimizer,
        scheduler=scheduler,
        hparams=bundle.hparams,
        tokenizer=tokenizer,
        cache_dir=run.cache_dir,
        ckpt_path=ckpt_path,
        trainer_params=train_params,
        byte_level=cfg.byte_level,
    )
    return trainer, train_model


def print_training_banner(bundle, services):
    """Print the final params/optimizer line and the API URL if serving."""
    print(
        f"[TRAINING] Starting with {bundle.num_params} parameters, "
        f"{bundle.optimizer_config['optimizer_name']} optimizer"
    )
    api_server = services.api_server
    if api_server:
        addr = api_server.get_api_addr()
        url = (
            f"{addr}/"
            if addr.startswith(("http://", "https://"))
            else f"http://{addr}/"
        )
        print(f"[TRAINING] API available at {url}")


def run_training(
    trainer,
    train_model,
    dataintegration,
    ckpt_path,
    services,
    progress_bar,
    on_clean_stop=None,
):
    """Run ``trainer.fit`` and tear down cleanly. Returns an exit code.

    A fit stopped by a signal returns normally with ``trainer.stop_signal``
    set, and exits ``128 + signal`` by the shell's convention: 130 for SIGINT,
    143 for SIGTERM, which is how every container stop arrives. A supervisor
    reading the exit code must never see a stopped run as a finished one.

    ``on_clean_stop`` runs whenever the fit ended without crashing (finished,
    or stopped by a signal or the user) and never after a crash, so the
    crash-loop breaker (``--reset-after``) counts crashes, not deploys.
    """
    import traceback

    from praxis.utils import graceful_shutdown

    api_server = services.api_server

    def cleanup_signal_handler(signum, frame):
        # During teardown a Ctrl+C should exit fast, not stall in another
        # graceful path.
        print("\n⚠️  Forcing exit...")
        os._exit(130)

    def teardown(code, reason, clean=True):
        if clean and on_clean_stop is not None:
            try:
                on_clean_stop()
            except Exception as e:  # never let bookkeeping block a shutdown
                print(f"[TRAIN] clean-stop hook failed: {e}")
        signal.signal(signal.SIGINT, cleanup_signal_handler)
        signal.signal(signal.SIGTERM, cleanup_signal_handler)
        graceful_shutdown(api_server, exit_code=code, reason=reason)
        return code  # unreachable; graceful_shutdown calls os._exit

    try:
        trainer.fit(train_model, dataintegration, ckpt_path=ckpt_path)
    except KeyboardInterrupt:
        print("\n[TRAIN] Interrupted by user")
        return teardown(130, "interrupted")
    except SystemExit as e:
        # A deliberate exit from inside the fit (the signal handler's second
        # Ctrl+C exits 130) still goes through the teardown with its code.
        code = e.code if isinstance(e.code, int) and e.code else 1
        print(f"\n[TRAIN] Exiting {code}")
        return teardown(code, "terminated", clean=False)
    except Exception:
        # A shutdown already in flight reclassifies this as a cancellation.
        # Tearing a running trainer down races with the code still executing in
        # it - a dataloader closing under a fetch, a stream going away under a
        # print - and those raise ordinary exceptions that arrive here. Reported
        # as "fatal error" they dump a full traceback rooted wherever the main
        # thread happened to be, which reads as a crash the user has to
        # investigate. The user asked for this stop; say so and exit 130.
        from praxis.utils.cuda_shutdown import get_cuda_shutdown_manager

        if get_cuda_shutdown_manager().is_shutting_down():
            print("\n[TRAIN] Interrupted by user")
            if os.environ.get("PRAXIS_DEBUG_SHUTDOWN"):
                traceback.print_exc()
            signum = getattr(trainer, "stop_signal", None)
            return teardown(128 + signum if signum else 130, "interrupted")

        if (
            progress_bar is not None
            and hasattr(progress_bar, "dashboard")
            and progress_bar.dashboard
        ):
            progress_bar.dashboard.crash_with_error(traceback.format_exc())
        else:
            traceback.print_exc()
        graceful_shutdown(api_server, exit_code=1, reason="fatal error")
        return 1

    signum = getattr(trainer, "stop_signal", None)
    if signum:
        name = signal.Signals(signum).name
        print(f"\n[TRAIN] Stopped by {name}; exiting {128 + signum}")
        return teardown(128 + signum, "interrupted" if signum == signal.SIGINT else "terminated")
    print("[TRAIN] Completed successfully")
    return teardown(0, "training complete")


def serve_model(services, generator) -> int:
    """Hold the process open with the model served but never trained.

    The ``--no-train`` path. Everything a training run stands up is already
    running by the time this is called - the API server, the web stack, the
    generator - so all that is left is to not start a training loop and not
    exit. Requests are answered on the Flask thread (the generator is built
    synchronous for this path), because the loop that would otherwise drain the
    queue is exactly the thing we are skipping.
    """
    from praxis.utils import graceful_shutdown

    api_server = services.api_server
    addr = api_server.get_api_addr() if api_server else None
    if addr:
        url = addr if addr.startswith(("http://", "https://")) else f"http://{addr}"
        print(f"[SERVE] Not training (--no-train). Model available at {url}/")
    else:
        print("[SERVE] Not training (--no-train). No API server is running.")

    stop = threading.Event()

    def _stop(signum, frame):
        stop.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    stop.wait()

    print("\n[SERVE] Interrupted by user")
    graceful_shutdown(api_server, exit_code=0, reason="serve stopped")
    return 0
