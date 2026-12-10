"""Background services started for a run: terminal dashboard, web server, spider.

Rank 0 starts the services; every rank runs the integrations' init hooks. The
web server lives in ``praxis.web`` and is imported only when a run serves it
(off with ``--no-web``); the dashboard in ``praxis.interface`` only when it is
on (off with ``--no-dashboard``). Their packages are the ``web`` and
``terminal`` extras, installed at runtime by :func:`ensure_service_extras` the
first time a run uses them.
"""

import importlib.util
import logging
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# Each matches the extra of the same name in pyproject.toml: import name to
# requirement.
SERVICE_EXTRAS: Dict[str, Dict[str, str]] = {
    "web": {
        "flask": "flask",
        "flask_cors": "flask-cors",
        "flask_socketio": "flask-socketio",
        "werkzeug": "werkzeug",
        "watchdog": "watchdog",
    },
    "terminal": {
        "blessed": "blessed",
        "asciichartpy": "asciichartpy",
    },
}


def _missing(extra: str) -> List[str]:
    return [
        requirement
        for module, requirement in SERVICE_EXTRAS[extra].items()
        if importlib.util.find_spec(module) is None
    ]


def ensure_service_extras(cfg) -> None:
    """Install the extras for the services this run starts, if missing.

    The web server is on unless ``--no-web`` and the dashboard unless
    ``--no-dashboard``, so a default run installs both on first launch and a
    run with both off never pulls them.
    """
    wanted = []
    if not cfg.no_web:
        wanted.append("web")
    if cfg.use_dashboard:
        wanted.append("terminal")
    for extra in wanted:
        missing = _missing(extra)
        if not missing:
            continue
        print(f"[ENV] Installing the '{extra}' extra ({', '.join(missing)})...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        except subprocess.CalledProcessError:
            flag = "--no-web" if extra == "web" else "--no-dashboard"
            sys.exit(
                f"[ERROR] Installing the '{extra}' extra failed. Install it with\n"
                f"        pip install {' '.join(missing)}\n"
                f"        or run with {flag}."
            )
        importlib.invalidate_caches()
        if _missing(extra):
            sys.exit(
                f"[ERROR] The '{extra}' extra installed but is not importable "
                "in this environment."
            )
        print(f"[ENV] '{extra}' extra installed.")


@dataclass
class Services:
    """Live background services started for a run (rank 0 only)."""

    api_server: Optional[Any] = None
    dashboard: Optional[Any] = None
    spider: Optional[Any] = None


def _start_spider(cfg):
    """Start the background spider when --spider was passed (rank 0 only)."""
    from praxis.spider import spider_settings

    settings = spider_settings(getattr(cfg.args, "spider", None))
    if settings is None:
        return None
    from praxis.spider.worker import SpiderWorker

    # A child of the web server's logger, so its lines reach whatever the
    # server attaches there - and still work when no server runs.
    worker = SpiderWorker(settings, logger=logging.getLogger("praxis.web.spider"))
    worker.start()
    print(f"[SPIDER] Watching the web ({settings.profile} profile)")
    return worker


def _create_dashboard(cfg, run):
    """Create the terminal dashboard up front so the web server can log to it."""
    if not cfg.use_dashboard:
        return None
    try:
        from praxis.interface import TerminalDashboard

        # TerminalInterface starts it later; we only construct it here.
        return TerminalDashboard(cfg.seed, run.truncated_hash)
    except Exception as e:
        print(f"Warning: Could not create dashboard for API logging: {e}")
        return None


def start_services(
    cfg, run, generator, tokenizer, integration_loader, param_stats, ckpt_path
):
    """Start the services (global rank 0) and run integration init hooks (all ranks).

    Init hooks run before datasets are loaded so integrations are ready when
    their datasets are checked.
    """
    dashboard = None
    api_server = None
    spider = None
    from praxis.trainers.strategy import global_rank

    # One set of services per run, on global rank 0, where the observing
    # callbacks run.
    if global_rank() == 0:
        dashboard = _create_dashboard(cfg, run)
        if not cfg.no_web:
            from praxis.web.services import build_api_server

            api_server = build_api_server(
                cfg, run, generator, tokenizer, integration_loader, param_stats, dashboard
            )
        elif integration_loader.get_api_server_hooks():
            print(
                "[WEB] --no-web: integrations that attach to the web server "
                "(e.g. ngrok, discord, cloudflare) will not start."
            )
        spider = _start_spider(cfg)

    integration_loader.run_init_hooks(
        cfg.args,
        run.cache_dir,
        ckpt_path=ckpt_path,
        truncated_hash=run.truncated_hash,
    )

    return Services(api_server=api_server, dashboard=dashboard, spider=spider)
