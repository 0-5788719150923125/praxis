"""Startup of the web server: frontend build, API server, its integration hooks."""

import importlib


def build_api_server(
    cfg, run, generator, tokenizer, integration_loader, param_stats, dashboard
):
    """Build the frontend, start the API server, and fire its hooks."""
    from praxis.environments import EnvironmentFeatures

    # Reload the web package so a dev iteration picks up recent changes.
    from praxis import web

    importlib.reload(web)
    from praxis.web import APIServer
    from praxis.web.src.build import build_dev

    print("[WEB] Building frontend...")
    build_dev()
    print("[WEB] ✓ Frontend build complete")

    api_server = APIServer(
        generator,
        cfg.host_name,
        cfg.port,
        tokenizer,
        integration_loader,
        param_stats,
        cfg.seed,
        truncated_hash=run.truncated_hash,
        full_hash=run.full_hash,
        dev_mode=(EnvironmentFeatures.get_active_environment() == "dev"),
        dashboard=dashboard,
        launch_command=run.full_command,
        config_file=getattr(cfg.args, "config_file", None),
        donations=getattr(cfg.args, "donations", "https://buymeacoffee.com/vectorrent"),
        author=getattr(cfg.args, "author", None),
        system_prompt=cfg.system_prompt,
        developer_prompt=cfg.developer_prompt,
        generation_kwargs=cfg.generation_kwargs,
    )
    api_server.start()

    for hook_func in integration_loader.get_api_server_hooks():
        hook_func(api_server.host, api_server.port)

    return api_server
