"""Graceful stop on SIGINT and SIGTERM.

The first signal sets ``trainer.should_stop`` and ``trainer.stop_signal``; the
loop checks the flag between batches (training and validation) and returns, and
``run_training`` exits ``128 + signal``. A second signal exits at once, a third
hard.
"""

import os
import signal
import sys
import threading

import torch

from praxis.callbacks.base import Callback
from praxis.data.datamodule import PraxisDataModule
from praxis.utils.cuda_shutdown import get_cuda_shutdown_manager


class SignalHandlerCallback(Callback):
    """Handle signals gracefully by setting trainer.should_stop."""

    def __init__(self):
        """Initialize signal handler callback."""
        super().__init__()
        self.original_sigint = None
        self.original_sigterm = None
        self.signal_count = 0
        self.trainer_ref = None
        self.datamodule_ref = None
        # Bound here, not only in on_fit_start: a signal arriving before the
        # fit starts (dataset setup can take minutes) otherwise raised
        # AttributeError inside the cleanup thread, skipping every remaining
        # step - dataloaders, CUDA, wandb, and the force-exit watchdog that is
        # the last line of defence against a hung shutdown.
        self.terminal_interface = None
        self.shutdown_lock = threading.Lock()
        self.cuda_manager = get_cuda_shutdown_manager()

    def on_fit_start(self, trainer, pl_module):
        """Install signal handlers when training starts."""
        self.trainer_ref = trainer

        # Try to get datamodule reference if available
        if hasattr(trainer, "datamodule"):
            self.datamodule_ref = trainer.datamodule

        # Find TerminalInterface callback to access dashboard
        self.terminal_interface = None
        if hasattr(trainer, "callbacks"):
            for callback in trainer.callbacks:
                if callback.__class__.__name__ == "TerminalInterface":
                    self.terminal_interface = callback
                    break

        # Enable fast CUDA shutdown mode
        self.cuda_manager.patch_synchronize_for_shutdown()

        # Save original handlers
        self.original_sigint = signal.getsignal(signal.SIGINT)
        self.original_sigterm = signal.getsignal(signal.SIGTERM)

        # Install our handlers
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    @staticmethod
    def _emit(message: str) -> None:
        """Print from signal context without ever raising.

        Python delivers a signal handler on the MAIN thread between bytecodes,
        so anything this raises surfaces as an exception at whatever line the
        main thread happened to be executing - a traceback rooted in unrelated
        code (a matmul, an optimizer scan) that the caller then has no way to
        recognise as "the user pressed Ctrl+C". A closed or detached stdout is
        enough to trigger it: printing to one raises ValueError("I/O operation
        on closed file"), and a clean cancellation gets reported as a crash.

        stdout is tried first (the dashboard captures it into the log panel),
        then the process's real stderr, then nothing at all. Silence is the
        correct last resort here - the shutdown itself still proceeds.
        """
        for stream in (sys.stdout, sys.__stderr__):
            try:
                if stream is None or getattr(stream, "closed", False):
                    continue
                stream.write(message)
                stream.flush()
                return
            except Exception:
                continue

    def _release_terminal(self) -> None:
        """Put the terminal back, without taking a lock.

        The paths that call this end in ``os._exit``, which runs no atexit
        handler and gives the dashboard no chance to release the alternate
        screen - that is how a run ends with box drawing left sitting in the
        shell. Deliberately lock-free: this can run in signal context, where
        blocking on a lock another thread holds would hang the process instead
        of killing it. The exit sequence is written only if we actually entered
        fullscreen, because an unmatched rmcup moves the cursor back into the
        scrollback and the next writes overwrite it.
        """
        dashboard = getattr(self.terminal_interface, "dashboard", None)
        manager = getattr(dashboard, "terminal_manager", None)
        try:
            if dashboard is not None:
                dashboard.running = False
                dashboard.dashboard_output.disable()
        except Exception:
            pass
        try:
            sequence = ""
            if manager is not None and getattr(manager, "in_fullscreen", False):
                manager.in_fullscreen = False
                manager.terminal_restored = True
                sequence += "\033[?1049l"  # leave the alternate screen
            sequence += "\033[0m\033[?25h"  # reset attributes, show cursor
            stream = sys.__stderr__
            if stream is not None and not getattr(stream, "closed", False):
                stream.write(sequence)
                stream.flush()
        except Exception:
            pass

    def _handle_signal(self, signum, frame):
        """Handle shutdown signals with minimal operations in signal context.

        Total by construction: nothing here may propagate, because an exception
        escaping a signal handler is indistinguishable from a genuine crash in
        the code it interrupted. Each step is independently guarded so a failure
        in one (a dead stream, a half-torn-down trainer) cannot skip the rest.
        """
        try:
            with self.shutdown_lock:
                self.signal_count += 1
                count = self.signal_count
        except Exception:
            count = 1

        if count == 1:
            # Flag FIRST, announce second: the flag is what stops training and
            # what lets teardown tell a cancellation from a crash, so it must
            # not be downstream of an I/O call that can fail.
            try:
                self.cuda_manager.request_shutdown()
            except Exception:
                pass
            try:
                if self.trainer_ref is not None:
                    self.trainer_ref.should_stop = True
                    self.trainer_ref.stop_signal = int(signum)
            except Exception:
                pass
            self._emit("\n🛑 Gracefully stopping training...\n")
            # Defer all cleanup to a thread outside signal context
            try:
                threading.Thread(target=self._deferred_cleanup, daemon=True).start()
            except Exception:
                pass
            # Don't re-send the signal: the loop sees the flag and returns.
            return

        if count == 2:
            # Second signal: Still try to be gentle
            self._emit("\n⚠️  Forcing shutdown...\n")
            try:
                self._immediate_cleanup()
            except Exception:
                pass
            sys.exit(130)

        # Third+ signal: immediate hard exit
        self._release_terminal()
        self._emit("\n💀 Emergency exit!\n")
        os._exit(130)

    def _immediate_cleanup(self):
        """Perform immediate critical cleanup before forced exit."""
        # Stop the dashboard FIRST: it owns the screen, and stop() waits for
        # the render thread to leave it. Writing escape sequences while that
        # thread is still painting is what interleaves the two.
        if self.terminal_interface and hasattr(self.terminal_interface, "dashboard"):
            try:
                dashboard = self.terminal_interface.dashboard
                if dashboard:
                    dashboard.stop()
            except:
                pass

        # Belt and braces if stop() could not finish.
        self._release_terminal()

    def _deferred_cleanup(self):
        """Perform cleanup operations outside of signal handler context."""
        # This runs in a separate thread, avoiding signal handler restrictions

        # 1. Restore terminal immediately (most important).
        #
        # Tell the interface it is shutting down BEFORE nulling the dashboard.
        # Training keeps running for a few batches after the signal, and the
        # inference hook falls back to printing when it finds no dashboard - so
        # nulling it first dumps rolling-context text straight onto the restored
        # terminal, mixed into whatever the shutdown is reporting.
        terminal = getattr(self, "terminal_interface", None)
        if terminal is not None:
            try:
                terminal.begin_shutdown()
            except Exception:
                pass
            try:
                dashboard = getattr(terminal, "dashboard", None)
                if dashboard:
                    dashboard.stop()
                    dashboard.__exit__(None, None, None)
                    terminal.dashboard = None
            except Exception:
                pass

        # Always try to restore cursor visibility
        try:
            sys.stderr.write("\033[?25h")
            sys.stderr.flush()
        except:
            pass

        # 2. Stop dataloaders
        try:
            if self.datamodule_ref and isinstance(
                self.datamodule_ref, PraxisDataModule
            ):
                self.datamodule_ref.shutdown_dataloaders(timeout=0.5)
        except Exception:
            pass

        # 3. Quick CUDA cleanup
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        # 4. Signal wandb to finish
        try:
            import wandb

            if wandb.run is not None:
                wandb.finish(quiet=True)
        except:
            pass

        # 5. Start a watchdog timer to force exit if the loop doesn't stop
        def force_exit_watchdog():
            """Force exit if the loop doesn't stop within the timeout."""
            import time

            time.sleep(5.0)  # Give the loop 5 seconds to stop gracefully
            if self.signal_count == 1:  # Only if still on first signal
                # Nothing runs after os._exit, so the screen has to be handed
                # back here or the dashboard's last frame is what the user is
                # left looking at.
                self._release_terminal()
                self._emit(
                    "\n⏱️  Timeout waiting for graceful shutdown, forcing exit...\n"
                )
                signum = getattr(self.trainer_ref, "stop_signal", None)
                os._exit(128 + signum if signum else 130)

        watchdog = threading.Thread(target=force_exit_watchdog, daemon=True)
        watchdog.start()

    def on_fit_end(self, trainer, pl_module):
        """Restore original signal handlers."""
        # Restore CUDA synchronize function
        self.cuda_manager.restore_synchronize()

        # Restore signal handlers
        if self.original_sigint is not None:
            signal.signal(signal.SIGINT, self.original_sigint)
        if self.original_sigterm is not None:
            signal.signal(signal.SIGTERM, self.original_sigterm)

    def on_exception(self, trainer, pl_module, exception):
        """Clean up after an exception escapes the fit, KeyboardInterrupt included."""
        if isinstance(exception, KeyboardInterrupt):
            print("   Performing cleanup after interrupt...")
            # Run our deferred cleanup if it hasn't run yet
            if self.signal_count == 0:
                self._deferred_cleanup()

        # Always restore handlers
        self.on_fit_end(trainer, pl_module)
