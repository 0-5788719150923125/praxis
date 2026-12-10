"""Run services (praxis/services.py): which extras a run installs, and a run
with the web server off."""

import subprocess
from types import SimpleNamespace

import pytest

import praxis.services as services


@pytest.fixture
def nothing_installed(monkeypatch):
    """Every service package missing; records what pip was asked for."""
    calls = []
    monkeypatch.setattr(services.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(
        services.subprocess, "check_call", lambda cmd: calls.append(cmd[4:])
    )
    return calls


def test_a_default_run_installs_both_extras(nothing_installed):
    with pytest.raises(SystemExit, match="not importable"):
        # find_spec still says missing after the install, which is the error.
        services.ensure_service_extras(SimpleNamespace(no_web=False, use_dashboard=True))
    assert nothing_installed == [list(services.SERVICE_EXTRAS["web"].values())]


def test_a_run_with_both_off_installs_nothing(nothing_installed):
    services.ensure_service_extras(SimpleNamespace(no_web=True, use_dashboard=False))
    assert nothing_installed == []


def test_a_failed_install_names_the_flag_that_avoids_it(monkeypatch):
    monkeypatch.setattr(services.importlib.util, "find_spec", lambda name: None)

    def fail(cmd):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(services.subprocess, "check_call", fail)
    with pytest.raises(SystemExit, match="--no-dashboard"):
        services.ensure_service_extras(SimpleNamespace(no_web=True, use_dashboard=True))


def test_no_web_starts_no_server_and_still_runs_init_hooks(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the web server was built under --no-web")

    import praxis.web.services

    monkeypatch.setattr(praxis.web.services, "build_api_server", forbidden)
    ran = []
    loader = SimpleNamespace(
        get_api_server_hooks=lambda: [],
        run_init_hooks=lambda *a, **k: ran.append(True),
    )
    cfg = SimpleNamespace(
        local_rank=0, use_dashboard=False, no_web=True, args=SimpleNamespace()
    )
    run = SimpleNamespace(cache_dir="/tmp", truncated_hash="abc")
    result = services.start_services(cfg, run, None, None, loader, {}, None)
    assert result.api_server is None
    assert ran == [True]


def test_no_web_cannot_serve_a_no_train_run():
    from praxis.cli.processors.args import ArgumentProcessor

    with pytest.raises(SystemExit, match="--no-train"):
        ArgumentProcessor.process_arguments(
            SimpleNamespace(no_web=True, no_train=True, encoder_type=None)
        )
