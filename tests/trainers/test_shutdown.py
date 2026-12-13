"""How a run ends, and what it reports for having ended that way.

SIGTERM is the case worth pinning: it is how every container stop arrives
(`docker stop`, `compose down`, systemd). The signal handler stops the fit at
the next batch and records the signal on the trainer, so ``fit`` returns
normally - and a run that returned normally must still not report success, or
a killed run is indistinguishable from a finished one.
"""

from types import SimpleNamespace

import pytest

from praxis.trainers import runtime


@pytest.fixture
def teardown(monkeypatch):
    """Capture what run_training asks graceful_shutdown to do."""
    calls = []

    def fake_shutdown(api_server, exit_code=0, reason=""):
        calls.append({"exit_code": exit_code, "reason": reason})

    monkeypatch.setattr("praxis.utils.graceful_shutdown", fake_shutdown)
    # Re-installing signal handlers is real work this test does not need, and
    # pytest runs on the main thread where it would actually take effect.
    monkeypatch.setattr(runtime.signal, "signal", lambda *a, **k: None)
    return calls


def _run(raises=None, stop_signal=None, on_clean_stop=None):
    """Drive run_training against a trainer whose fit does one thing."""

    class Trainer:
        def fit(self, *args, **kwargs):
            self.stop_signal = stop_signal
            if raises is not None:
                raise raises

    services = SimpleNamespace(api_server=None)
    return runtime.run_training(
        Trainer(), None, None, None, services, None, on_clean_stop=on_clean_stop
    )


def test_a_completed_fit_exits_zero(teardown):
    _run()
    assert teardown == [{"exit_code": 0, "reason": "training complete"}]


def test_sigterm_tears_down_gracefully_and_does_not_report_success(teardown):
    """The bug: `docker events` recorded a terminated run as `exitCode=0`."""
    import signal

    code = _run(stop_signal=signal.SIGTERM)

    assert code == 143, "128 + SIGTERM, the shell convention"
    assert teardown[0]["exit_code"] == 143


def test_a_drained_sigint_exits_130(teardown):
    import signal

    assert _run(stop_signal=signal.SIGINT) == 130
    assert teardown[0]["exit_code"] == 130


def test_an_explicit_nonzero_exit_code_is_preserved(teardown):
    """A deliberate `sys.exit(2)` from inside the fit still means 2."""
    assert _run(raises=SystemExit(2)) == 2
    assert teardown[0]["exit_code"] == 2


def test_keyboard_interrupt_still_exits_130(teardown):
    assert _run(raises=KeyboardInterrupt()) == 130
    assert teardown == [{"exit_code": 130, "reason": "interrupted"}]


def test_a_real_crash_still_exits_one(teardown):
    assert _run(raises=RuntimeError("boom")) == 1
    assert teardown[0]["exit_code"] == 1


@pytest.mark.parametrize(
    "case,clean",
    [
        ({"stop_signal": 15}, True),  # a deploy or a reboot: SIGTERM
        ({"stop_signal": 2}, True),
        ({}, True),
        ({"raises": KeyboardInterrupt()}, True),
        ({"raises": RuntimeError("boom")}, False),
        ({"raises": SystemExit(2)}, False),
    ],
)
def test_only_a_crash_keeps_the_crash_loop_count(teardown, case, clean):
    """The bug: on 2026-12-13 a deploy, a patch-window reboot and another
    deploy, all within one checkpoint interval, counted as three crashed
    launches, and --reset-after 3 wiped a healthy 1536-step run. A stop by
    signal is no crash, so it clears the count; a crash never does."""
    calls = []
    _run(on_clean_stop=lambda: calls.append(1), **case)
    assert bool(calls) is clean


def test_a_failing_clean_stop_hook_never_blocks_the_shutdown(teardown):
    def broken():
        raise OSError("read-only")

    assert _run(stop_signal=15, on_clean_stop=broken) == 143
    assert teardown[0]["exit_code"] == 143
