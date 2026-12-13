#!/usr/bin/env python3
"""Main entrypoint script for Praxis language models.

main() reads top-to-bottom as the training pipeline; each step lives in
its domain package (cli, data, trainers, callbacks, web, ...).
"""

from praxis.utils import configure_cuda_allocator, configure_multiprocessing

# Force 'spawn' before importing anything that may touch CUDA or spawn a
# DataLoader worker. The DataModule reads this to decide num_workers.
configure_multiprocessing()

# Default the CUDA allocator to expandable segments (curbs reserved-VRAM
# fragmentation from variable-shape workloads). Must precede CUDA init.
configure_cuda_allocator()

import sys

from praxis.callbacks import build_training_callbacks, create_printing_progress_bar
from praxis.cli import RunConfig, create_praxis_config, integration_loader, parse_cli
from praxis.data import get_datamodules
from praxis.data.runs import print_runs, setup_training_run
from praxis.inference import Generator
from praxis.optimization import build_optimizer_and_scheduler, safe_parameter_stats
from praxis.tokenizers import create_tokenizer
from praxis.tokenizers.train import run_train_tokenizer_cli
from praxis.trainers import (
    assemble_model,
    assemble_trainer,
    build_model_info,
    print_training_banner,
    run_training,
    serve_model,
    setup_environment,
)
from praxis.utils import (
    resolve_resume_checkpoint,
    show_launch_animation,
    update_license_timestamp,
)
from praxis.vision import vision_image_size


def main():
    """Configure, build, and run one training session."""
    args, processed_args = parse_cli()
    setup_environment(
        no_docs=processed_args.get("no_docs", False),
        precision=processed_args.get("precision"),
        device=processed_args.get("device", "cpu"),
    )
    cfg = RunConfig.from_args(processed_args, args)

    # Shortcut modes that exit before building a model.
    if cfg.list_runs:
        return print_runs(cfg.cache_dir)
    if cfg.train_tokenizer:
        return run_train_tokenizer_cli(cfg)

    # The web server and the terminal dashboard are extras, fetched the first
    # time a run uses them.
    from praxis.services import ensure_service_extras

    ensure_service_extras(cfg)

    # Rank and device first: the data stream is split by rank as it is built.
    from praxis.trainers.strategy import prepare_topology

    prepare_topology(cfg)
    run = setup_training_run(cfg)

    tokenizer = create_tokenizer(
        vocab_size=cfg.vocab_size,
        encoder_type=cfg.encoder_type,
        tokenizer_type=cfg.tokenizer_type,
        cache_dir=run.cache_dir,
        chat_format=cfg.chat_format,
        # Set only on the foreign-model path, where the checkpoint's own
        # tokenizer is the only one its weights mean anything against.
        model_name=cfg.model_name,
        model_revision=cfg.model_revision,
    )
    # The tokenizer owns vocab_size, so the config reconciles against it.
    config = create_praxis_config(args, tokenizer)
    cfg.vocab_size = config.vocab_size

    bundle = assemble_model(cfg, config)
    model_info = build_model_info(cfg, config, bundle, run)
    ckpt_path = resolve_resume_checkpoint(run.cache_dir, cfg.reset)

    # --no-train has no training loop to drain the request queue, so the
    # generator answers each request in place, on the caller's thread.
    from praxis.trainers.mono_forward import inference_model

    generator = Generator(
        inference_model(cfg.trainer_type, bundle.model),
        tokenizer,
        device=cfg.device,
        synchronous=cfg.no_train,
    )
    # Pay any one-time decode setup (compiling the decode-time memory bodies at
    # every bucket rung) HERE, where nothing is waiting on it. The alternative
    # is that it lands inside the first request, and the web chat gives up
    # after 60s while a single forward cannot be interrupted. A no-op unless
    # decode compilation is enabled for this run.
    generator.backend.warmup()
    param_stats = safe_parameter_stats(bundle.model)

    # Services first (so dataset loading can log to them), then init hooks.
    from praxis.data.run_spec import snapshot_run_spec
    from praxis.services import start_services

    services = start_services(
        cfg, run, generator, tokenizer, integration_loader, param_stats, ckpt_path
    )

    if cfg.no_train:
        # Everything a run needs to be inspectable is up; the training loop is
        # the only thing skipped. Snapshot the spec as a fit would, so the
        # Identity tab reads the same either way.
        snapshot_run_spec(cfg, run, generator, param_stats, services)
        show_launch_animation(bundle.model, run.truncated_hash)
        update_license_timestamp()
        return serve_model(services, generator)

    dataintegration = get_datamodules(
        cfg.seed,
        cfg.train_datasets,
        cfg.validation_datasets,
        tokenizer,
        bundle.hparams,
        cfg.data_path,
        cfg.rl_type,
        run_dir=run.cache_dir,
        data_metrics_log_interval=50,
        enable_chat_validation=True,  # Always enabled
        strict_chat_validation=False,  # Warning mode (skip invalid docs)
        weighting_mode=cfg.sampler_mode,
        seq_curriculum=cfg.seq_curriculum,
        image_size=vision_image_size(bundle.model),
    )

    warmup_steps = config.warmup_steps or bundle.hparams["target_batch_size"] * 4
    optimizer, scheduler, param_stats = build_optimizer_and_scheduler(
        bundle.model,
        cfg,
        bundle.optimizer_config,
        bundle.disable_schedule,
        warmup_steps,
        services,
        param_stats,
    )

    # Snapshot the run spec so the Identity tab can inspect it after exit.
    snapshot_run_spec(cfg, run, generator, param_stats, services)

    progress_bar = create_printing_progress_bar(
        process_position=0, leave=True, use_dashboard=cfg.use_dashboard
    )
    callbacks = build_training_callbacks(
        cfg,
        run,
        bundle.model,
        config,
        bundle.hparams,
        tokenizer,
        generator,
        dataintegration,
        services,
        progress_bar,
        model_info,
    )

    trainer, train_model = assemble_trainer(
        cfg,
        run,
        bundle,
        optimizer,
        scheduler,
        tokenizer,
        ckpt_path,
        callbacks,
    )

    show_launch_animation(bundle.model, run.truncated_hash)
    print_training_banner(bundle, services)
    update_license_timestamp()

    # A run that stops without crashing (a deploy, a reboot) is no crash loop:
    # clear its --reset-after count, or three restarts between checkpoints
    # would wipe a healthy run.
    from praxis.data.runs import RunManager

    return run_training(
        trainer,
        train_model,
        dataintegration,
        ckpt_path,
        services,
        progress_bar,
        on_clean_stop=lambda: RunManager(cfg.cache_dir).clear_reset_marker(
            run.truncated_hash
        ),
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
