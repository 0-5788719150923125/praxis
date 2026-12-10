"""Core terminal dashboard implementation."""

import atexit
import logging
import math
import random
import shutil
import sys
import time
import warnings
from collections import deque
from datetime import datetime
from threading import Lock, RLock, Thread, current_thread

import blessed

from praxis.metrics.live import MetricsState

from .io import DashboardOutput, DashboardStreamHandler, LogCapture
from .rendering import ChartRenderer, FrameBuilder, PanelRenderer, TextUtils
from .rendering.differential import TerminalDifferentialRenderer
from .state import ActivityMonitor, DashboardRegistry
from .terminal import TerminalStateManager, managed_terminal
from .visualization import ForestFireAutomata


class TerminalDashboard:
    """Main terminal dashboard class."""

    def __init__(
        self, seed, arg_hash="000000", max_data_points=1000, max_log_lines=200
    ):
        # Core components
        self.term = blessed.Terminal()
        self.state = MetricsState(max_data_points)
        self.terminal_manager = TerminalStateManager()
        self.activity_monitor = ActivityMonitor()

        # Rendering components
        self.text_utils = TextUtils()
        self.frame_builder = FrameBuilder()
        self.chart_renderer = ChartRenderer()
        self.panel_renderer = PanelRenderer()
        self.differential_renderer = TerminalDifferentialRenderer(self.term)

        # State initialization
        self.state.seed = seed
        self.state.arg_hash = arg_hash
        self.max_log_lines = max_log_lines
        self.log_buffer = deque(maxlen=max_log_lines)

        # Display state
        self.running = False
        self.lock = Lock()
        # The render thread is the only writer to the terminal, and stopping it
        # is a handshake, not a flag flip: see stop().
        self._render_thread = None
        self._stop_lock = RLock()
        self._paint_lock = Lock()
        self._streams_captured = False
        # Distinct from terminal_manager.terminal_restored, which only says
        # whether the terminal needs restoring - headless callers set that flag
        # up front precisely because they never took the terminal. This one says
        # the dashboard HAD a screen and has since given it back, which is the
        # condition under which a log line has nowhere to be rendered.
        self._screen_released = False
        self.previous_size = self._get_terminal_size()
        self.previous_frame = None
        self.fullscreen_log_mode = False  # Flag for fullscreen log mode
        self.log_scroll_offset = 0  # Scroll position for fullscreen log view
        # Freeze ('f'): stop writing to the screen so a terminal text selection
        # survives. The terminal owns the selection, not us - there is no escape
        # sequence that preserves one across a rewrite of the selected cells, and
        # the LOGS panel SCROLLS, so every line in it changes every frame even
        # under differential rendering. Not drawing at all is the only thing that
        # actually works. Nothing is lost: the log buffer keeps filling and the
        # screen resyncs on unfreeze.
        self.frozen = False

        # Correlation animation state
        self.correlation_frame = 0  # Frame counter for animations
        self.correlation_phase = 0.0  # Phase for oscillations
        self.correlation_twisted = False  # Whether to show twisted/mixed polarity

        # I/O management
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        self.dashboard_output = DashboardOutput(self.original_stdout)
        self.log_capture = LogCapture(self)

        # Visual elements
        self.game_of_life = None

        # Error handling
        self.error_exit = False
        self.error_message = None

        # Set up logging - intercept ALL loggers
        handler = DashboardStreamHandler(self)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)

        # Configure root logger to capture everything
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)  # Capture INFO and above from all sources

        # Remove all existing handlers from root logger to avoid duplicates
        root_logger.handlers = []
        root_logger.addHandler(handler)

        # Store original logging class to restore later if needed
        self._original_logger_class = logging.getLoggerClass()

        from praxis.utils.log_noise import is_noisy

        # Create a custom logger class that automatically uses our handler
        class DashboardLogger(logging.Logger):
            def __init__(self, name, level=logging.NOTSET):
                super().__init__(name, level)
                # Ensure all loggers created use the dashboard handler
                if name != "":  # Don't modify root logger again
                    self.handlers = []
                    self.addHandler(handler)
                    self.propagate = False
                    # Keep known-noisy loggers (HTTP downloads, torch.compile)
                    # quiet even when created after this point.
                    if is_noisy(name):
                        self.setLevel(logging.WARNING)

        # Set our custom logger class as the default
        logging.setLoggerClass(DashboardLogger)

        # For already-created loggers, retrofit them with our handler
        for name in list(logging.Logger.manager.loggerDict.keys()):
            logger = logging.getLogger(name)
            if isinstance(logger, logging.Logger):  # Skip PlaceHolder objects
                logger.handlers = []
                logger.addHandler(handler)
                logger.propagate = False
                # INFO for our own output; WARNING for the noisy third parties
                # so their download/compile chatter doesn't bury the CLI.
                logger.setLevel(logging.WARNING if is_noisy(name) else logging.INFO)

        # Capture warnings
        warnings.showwarning = self.show_warning

        # Register cleanup
        atexit.register(self._cleanup)

    def show_warning(self, message, category, filename, lineno, file=None, line=None):
        warning_message = warnings.formatwarning(
            message, category, filename, lineno, line
        )
        self.add_log(warning_message)

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager - always restore terminal."""
        self.stop()
        if not self.terminal_manager.terminal_restored:
            self.terminal_manager.restore_terminal()
        # Don't suppress exceptions
        return False

    def _cleanup(self):
        """Cleanup on exit."""
        if self.running:
            self.stop()

        # Restore original logger class
        if hasattr(self, "_original_logger_class"):
            logging.setLoggerClass(self._original_logger_class)

        # Always try to restore terminal on cleanup
        if not self.terminal_manager.terminal_restored:
            self.terminal_manager.restore_terminal()

    def _get_terminal_size(self):
        return shutil.get_terminal_size()

    def start(self):
        """Start the dashboard."""
        self.running = True
        self._screen_released = False

        # A restarted dashboard claims a fresh screen: clear the restored flag
        # and reopen the painter's output tap, both of which stop() shut.
        self.terminal_manager.reset()
        self.dashboard_output.enable()
        self.differential_renderer.reset()

        # Save terminal state
        self.terminal_manager.save_state()

        # Register terminal restoration with shutdown manager
        try:
            from praxis.utils.system import get_shutdown_manager

            shutdown_manager = get_shutdown_manager()
            shutdown_manager.register_cleanup(
                self.terminal_manager.restore_terminal_safe, priority=10
            )
        except ImportError:
            pass

        # Capture stdout and stderr
        sys.stdout = self.log_capture
        sys.stderr = self.log_capture
        self._streams_captured = True

        # Force unbuffered output
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(line_buffering=True)
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(line_buffering=True)

        # Start dashboard thread. Daemon, so a wedged painter can never hold
        # the interpreter open past the force-exit watchdog.
        self._render_thread = Thread(
            target=self._run_dashboard, name="dashboard-render", daemon=True
        )
        self._render_thread.start()

    def _release_streams(self):
        """Give sys.stdout/stderr back, but only if we were the ones to take them."""
        if not self._streams_captured:
            return
        self._streams_captured = False
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr

    def _join_render_thread(self, timeout=2.0):
        """Wait for the painter to leave the screen.

        Returns True if it stopped. Called from the render thread itself
        (crash_with_error) this is a no-op - joining yourself deadlocks.
        """
        thread = self._render_thread
        if thread is None or not thread.is_alive():
            return True
        if thread is current_thread():
            return False
        thread.join(timeout)
        return not thread.is_alive()

    def stop(self, error=False):
        """Stop the dashboard and hand the terminal back.

        Order is the whole point, and getting it wrong is what wrote dashboard
        frames into the user's scrollback on Ctrl+C. ``stop`` is called from the
        signal handler's cleanup thread while the render thread is mid-frame or
        asleep in its 100ms tick; flipping ``running`` and immediately leaving
        fullscreen let that in-flight frame paint absolute-positioned box
        drawing onto the restored screen, interleaved with the shutdown's own
        prints. So:

          1. tell the painter to stop,
          2. wait for it to actually stop and release the screen,
          3. only then give stdout/stderr back to the process.

        If the painter will not stop in time we shut its output tap instead, so
        the worst case is a missing frame rather than a corrupted terminal.
        """
        with self._stop_lock:
            self.running = False
            self.error_exit = error

            # The render thread owns the alternate screen and releases it on
            # its way out of managed_terminal.
            self._join_render_thread()
            # Shut the painter's private tap on the real stdout unconditionally:
            # a wedged thread waking late, or one we could not join because we
            # ARE it, must not be able to write to a terminal we no longer own.
            self.dashboard_output.disable()

            # Perform terminal restoration (a no-op if the painter already did)
            if not self.terminal_manager.terminal_restored:
                self.terminal_manager.restore_terminal()

            # Screen is ours again: hand stdout/stderr back so shutdown output
            # goes to the real terminal instead of a log panel nobody renders.
            self._screen_released = True
            self._release_streams()

    def crash_with_error(self, error_text):
        """Immediately crash the dashboard and display the error."""
        # Force stop the dashboard. This runs ON the render thread, so no
        # further frame can be produced once running is clear - but the tap is
        # closed anyway, because the error path below writes to the same
        # terminal we are about to release.
        self.running = False
        self.error_exit = True
        self._screen_released = True
        self.dashboard_output.disable()

        # Release the screen BEFORE handing stdout back, so anything another
        # thread prints in the meantime lands on the restored terminal rather
        # than on the alternate screen we are tearing down.
        if not self.terminal_manager.terminal_restored:
            self.terminal_manager.restore_terminal()

        self._release_streams()

        # Small delay to ensure terminal mode switch completes
        time.sleep(0.1)

        # Show error
        print("\n\n", file=sys.stderr)
        print(
            "🚨 TRAINING CRASHED - Dashboard terminated to show error:", file=sys.stderr
        )
        print("=" * 80, file=sys.stderr)

        if not error_text or error_text.strip() == "":
            error_text = "Unknown error occurred (no error message captured)"

        print(error_text, file=sys.stderr)
        print("=" * 80, file=sys.stderr)

        self.error_message = error_text
        sys.stderr.flush()
        sys.exit(1)

    def add_log(self, message):
        """Add a log message.

        Once the dashboard has released the screen there is no LOG panel left
        to render into, and the dashboard strips every other handler off every
        logger when it starts - so buffering here would silently swallow all of
        the shutdown's logging. Forward to the real stderr instead.
        """
        if self._screen_released:
            self._log_to_original(message)
            return

        with self.lock:
            # Strip ANSI codes and split the message into lines
            stripped_message = self.text_utils.strip_ansi(message)
            # Don't strip lines - preserve them as-is, but filter empty ones
            new_lines = [line for line in stripped_message.splitlines() if line]
            # Handle single line messages without newlines
            if not new_lines and stripped_message.strip():
                new_lines = [stripped_message.strip()]
            self.log_buffer.extend(new_lines)

            # Also push to LiveMetrics for web streaming
            try:
                from praxis.metrics.live import LiveMetrics

                lm = LiveMetrics()
                for line in new_lines:
                    lm.add_log(line)
            except Exception:
                pass

    def _log_to_original(self, message):
        """Write a log line to the process's real stderr, never raising."""
        try:
            text = self.text_utils.strip_ansi(str(message)).rstrip()
            if not text:
                return
            self.original_stderr.write(text + "\n")
            self.original_stderr.flush()
        except Exception:
            pass

    def force_redraw(self):
        """Force a full redraw."""
        self.previous_frame = None
        # The differential renderer keeps its own copy of the last frame;
        # clearing ours alone left it happily diffing against stale state,
        # which is why a corrupted line never healed on its own.
        self.differential_renderer.reset()

    def resync_screen(self):
        """Rewrite every cell on the next frame without clearing (no flicker)."""
        self.differential_renderer.request_repaint()

    # Metric update methods - delegate to state
    def update_seed(self, seed):
        self.state.update_seed(seed)

    def set_mode(self, mode="train"):
        self.state.set_mode(mode)
        self.force_redraw()

    def set_stage(self, stage="preflight"):
        self.state.set_stage(stage)
        self.force_redraw()

    def set_start_time(self, time):
        self.state.set_start_time(time)

    def update_status(self, status):
        self.state.update_status(status)

    def update_params(self, total_params):
        self.state.update_params(total_params)
        self.force_redraw()

    def update_loss(self, train_loss):
        self.activity_monitor.mark_activity()
        self.state.update_loss(train_loss)

    def update_val(self, val_loss):
        self.state.update_val(val_loss)

    def update_accuracy(self, acc0, acc1):
        self.state.update_accuracy(acc0, acc1)

    def update_fitness(self, fitness):
        self.state.update_fitness(fitness)

    def update_memory(self, churn):
        self.state.update_memory(churn)

    def update_step(self, step):
        self.activity_monitor.mark_activity()
        self.state.update_step(step)

    def update_batch(self, batch):
        self.activity_monitor.mark_activity()
        self.state.update_batch(batch)

    def update_rate(self, seconds):
        self.state.update_rate(seconds)

    def update_tokens(self, num_tokens):
        self.state.update_tokens(num_tokens)

    def update_context_tokens(self, context_tokens):
        self.state.update_context_tokens(context_tokens)

    def update_layer_count(self, num_local, num_remote):
        self.state.update_layer_count(num_local, num_remote)

    def update_url(self, url):
        self.state.update_url(url)

    def update_info(self, info_dict):
        self.state.update_info(info_dict)

    def hours_since(self):
        return self.state.hours_since()

    def _update_screen(self, new_frame):
        """Update the terminal screen with a new frame."""
        # Normalize against the real terminal width, not the frame's own idea
        # of it. This is the single chokepoint every frame passes through.
        new_frame = self.frame_builder.correct_borders(
            new_frame, self._get_terminal_size().columns
        )

        # Store frame for web streaming. Unconditional: the web Terminal still
        # wants the frame even when the CLI no longer owns the screen.
        self.previous_frame = new_frame

        # Use differential renderer for efficient character-level updates.
        # The check is inside the lock and re-checked after acquiring it: stop()
        # can land between the two, and a frame that escapes here after the
        # terminal is restored is exactly the scrollback corruption this guards.
        with self._paint_lock:
            if not self.running or self.terminal_manager.terminal_restored:
                return
            self.differential_renderer.render_frame(new_frame, self.dashboard_output)

    def _create_frame(self):
        """Create a new dashboard frame."""
        # Get current terminal size
        current_size = self._get_terminal_size()

        # Check if terminal size has changed
        if current_size != self.previous_size:
            self.force_redraw()  # Terminal resized - clear and redraw
            self.previous_size = current_size

        width, height = current_size
        height -= 4  # Adjust for status bar and borders
        width -= 3  # Adjust for left and right borders

        if width <= 0 or height <= 0:
            # Prevent negative or zero dimensions
            return [" " * current_size.columns for _ in range(current_size.lines)]

        half_width = width // 2
        right_width = width - half_width

        frame = []
        frame.append(self.frame_builder.create_top_border(half_width, right_width))

        # Split the lower-left panel into two parts
        lower_left_quarter_width = half_width // 2
        lower_right_quarter_width = half_width - lower_left_quarter_width

        with self.lock:
            train_chart = self.chart_renderer.draw_chart(
                self.state.train_losses, right_width, (height // 2) - 1
            )
            sim_lines, self.game_of_life = self.panel_renderer.draw_simulation_panel(
                self.game_of_life, lower_left_quarter_width, (height // 2) - 1
            )
            info_chart = self.panel_renderer.draw_info_panel(
                self.state.info_dict, lower_right_quarter_width, (height // 2) - 1
            )

        # Wrap the entire status text
        status_lines = self.text_utils.wrap_text(self.state.status_text, half_width)

        # Calculate the maximum number of lines that can fit in the status section
        max_status_lines = (height // 2) - 3

        # If status_lines exceed max_status_lines, keep only the most recent lines
        if len(status_lines) > max_status_lines:
            status_lines = status_lines[-max_status_lines:]

        # Calculate available lines for LOG section
        log_available_lines = height - (height // 2) - 2 - 3
        log_text = "\n".join(list(self.log_buffer)[-log_available_lines:])
        log_lines = self.text_utils.wrap_text(log_text, right_width)

        # Pad status_lines and log_lines if they're shorter than the available space
        status_lines += [""] * (max_status_lines - len(status_lines))
        log_lines += [""] * (log_available_lines - len(log_lines))

        for i in range(height):
            left_content = " " * half_width
            right_content = " " * right_width

            if i == 0:
                # First line with metrics
                train_loss = (
                    self.state.train_losses[-1] if self.state.train_losses else 0
                )
                text = f" ERROR: {train_loss:.4f}"
                if self.state.val_loss is not None:
                    text += f" || VALIDATION: {self.state.val_loss:.4f}"
                if self.state.fitness is not None:
                    text += f" || FITNESS: {self.state.fitness:.4f}%"
                if self.state.memory_churn is not None:
                    text += f" || SURPRISE: {self.state.memory_churn:.2f}%"
                if self.state.accuracy is not None:
                    text += f" || ACCURACY: {self.state.accuracy[0]:.3f} || CONFIDENCE: {self.state.accuracy[1]:.3f}"
                right_content = self.text_utils.truncate_to_width(text, right_width)
                right_content = right_content.ljust(right_width)

                # Build the left content with HASH and CTX
                ctx_tokens = self.state.context_tokens
                left_text = f" HASH: {self.state.arg_hash} || CONTEXT: {ctx_tokens} {'token' if ctx_tokens == 1 else 'tokens'}"
                left_content = self.text_utils.truncate_to_width(left_text, half_width)
                left_content = left_content.ljust(half_width)

            elif i == 1:
                left_content = "─" * half_width
                right_content = "─" * right_width

            elif i < (height // 2) - 1:
                if i - 2 < len(status_lines):
                    left_content = status_lines[i - 2]
                if i - 2 < len(train_chart):
                    right_content = train_chart[i - 2]

            elif i == (height // 2) - 1:
                left_content = "═" * half_width
                right_content = "═" * right_width

            elif i == (height // 2):
                # Update animation state
                self.correlation_frame += 1

                # Polarity changes - same as before (10% chance)
                if random.random() < 0.1:
                    self.state.sign = -1 * self.state.sign

                # Toggle twisted mode - 10% chance
                if random.random() < 0.1:
                    self.correlation_twisted = not self.correlation_twisted

                # Create oscillating patterns with varying frequencies
                # Primary wave - slow expansion/contraction
                primary_wave = math.sin(self.correlation_frame * 0.05)

                # Secondary wave - faster oscillation that modulates the primary
                secondary_wave = math.sin(self.correlation_frame * 0.15) * 0.3

                # Tertiary wave - even faster, creates "breathing" effect
                tertiary_wave = math.sin(self.correlation_frame * 0.25) * 0.2

                # Combine waves with phase shifting for more complex patterns
                self.correlation_phase += 0.02 + (
                    math.sin(self.correlation_frame * 0.01) * 0.01
                )
                phase_shift = math.sin(self.correlation_phase) * 0.5

                # Calculate final amplitude (1-10 symbols, weighted towards fewer)
                combined = primary_wave + secondary_wave + tertiary_wave + phase_shift
                # Normalize to 0-1 range
                normalized = (combined + 2.0) / 4.0
                # Use a power function to bias towards lower values
                # Squaring makes lower values more common
                weighted = normalized**1.5  # Power of 1.5 gives nice distribution
                # Map to 1-10 symbols
                num_symbols = 1 + int(weighted * 9)

                # Build the symbol string based on twisted mode
                if self.correlation_twisted:
                    # Twisted mode - show mixed polarity
                    # Calculate the boundary position between + and -
                    # Use a different oscillation for the boundary shift
                    boundary_wave = math.sin(self.correlation_frame * 0.08) * 0.5
                    boundary_wave += math.sin(self.correlation_frame * 0.03) * 0.3
                    # Normalize boundary position to 0-1
                    boundary_pos = (boundary_wave + 1.0) / 2.0

                    # Calculate how many symbols are positive vs negative
                    num_positive = int(boundary_pos * num_symbols + 0.5)
                    num_negative = num_symbols - num_positive

                    # Determine primary polarity based on state.sign
                    if self.state.sign == 1:
                        # Positive dominant
                        value = "+" * num_positive + "-" * num_negative
                    else:
                        # Negative dominant
                        value = "-" * num_positive + "+" * num_negative
                else:
                    # Regular mode - single polarity
                    symbol = "+" if self.state.sign == 1 else "-"
                    value = symbol * num_symbols

                # Split the left section into two parts
                attention_label = f" CORRELATION: {value}"
                info_label = " INFO"
                attention_content = attention_label.ljust(lower_left_quarter_width)[
                    :lower_left_quarter_width
                ]
                info_content = info_label.ljust(lower_right_quarter_width)[
                    :lower_right_quarter_width
                ]
                left_content = attention_content + "║" + info_content
                right_content = " LOG (Press 'L' to fullscreen)".ljust(right_width)[
                    :right_width
                ]

            elif i == (height // 2) + 1:
                # Split the separator line for the lower left panel
                left_content = (
                    "─" * lower_left_quarter_width
                    + "╫"
                    + "─" * lower_right_quarter_width
                )
                right_content = "─" * right_width

            elif i > (height // 2) + 1:
                chart_index = i - (height // 2) - 2
                # Left side split into two parts
                sim_content = " " * lower_left_quarter_width
                info_content = " " * lower_right_quarter_width
                if chart_index < len(sim_lines):
                    sim_content = sim_lines[chart_index]
                if chart_index < len(info_chart):
                    info_content = info_chart[chart_index]

                # Ensure both parts are exactly the right width
                sim_content = sim_content.ljust(lower_left_quarter_width)[
                    :lower_left_quarter_width
                ]
                info_content = info_content.ljust(lower_right_quarter_width)[
                    :lower_right_quarter_width
                ]
                left_content = sim_content + "║" + info_content

                log_index = i - (height // 2) - 2
                if log_index < len(log_lines):
                    right_content = log_lines[log_index]

            # Truncate and pad content
            left_content = self.text_utils.truncate_to_width(left_content, half_width)
            left_content = self.text_utils.visual_ljust(left_content, half_width)

            right_content = self.text_utils.truncate_to_width(
                right_content, right_width
            )
            right_content = self.text_utils.visual_ljust(right_content, right_width)

            # Combine the content with borders
            frame.append(f"║{left_content}║{right_content}║")

        frame.append(
            self.frame_builder.create_footer_separator(half_width, right_width)
        )

        with self.lock:
            elapsed = self.hours_since()
            footer_text = (
                f" PRAXIS:{str(self.state.seed)} | {self.state.total_params} | STAGE: {self.state.stage} | "
                f"AGE: {elapsed:.2f}h | TOKENS: {self.state.num_tokens:.2f}B | BATCH: {int(self.state.batch)}, STEP: {int(self.state.step)}, "
                f"RATE: {self.state.rate:.2f}s | {self.state.url}"
            )
            # Truncate and pad the footer text to fit the width
            footer_text = self.text_utils.truncate_to_width(footer_text, width + 1)
            footer_text = footer_text.ljust(width + 1)
            frame.append("║" + footer_text + "║")

        # Add bottom border
        frame.append(self.frame_builder.create_bottom_border(width))

        return frame

    def _handle_keyboard_input(self, key):
        """Handle keyboard input for dashboard controls."""
        # Freeze the screen with 'f' or 'F', in either mode. Checked first so it
        # works from fullscreen log view, which is where copying happens.
        if key.lower() == "f":
            self.frozen = not self.frozen
            if self.frozen:
                # Say so BEFORE freezing, and on the bottom border row - one
                # line, written once, far from anything being selected. A frozen
                # dashboard that looked hung would be worse than the problem.
                self._draw_freeze_banner(True)
            else:
                self._draw_freeze_banner(False)
                self.resync_screen()
            return

        # Toggle fullscreen log mode with 'l' or 'L' key
        if key.lower() == "l":
            self.fullscreen_log_mode = not self.fullscreen_log_mode
            # Clear the screen when switching modes
            self.force_redraw()
            # Reset scroll position when entering/exiting fullscreen
            if not self.fullscreen_log_mode:
                self.log_scroll_offset = 0
            # Add a notification to the log
            mode_name = "fullscreen log" if self.fullscreen_log_mode else "dashboard"
            self.add_log(
                f"Switched to {mode_name} mode (press 'L' to toggle, "
                "'f' to freeze the screen for copying)"
            )

        # Handle scrolling in fullscreen log mode
        elif self.fullscreen_log_mode:
            total_logs = len(self.log_buffer)
            available_height = self._get_terminal_size().lines - 2
            max_scroll = max(0, total_logs - available_height)

            if key.name == "KEY_UP":
                # Scroll up (show older logs)
                self.log_scroll_offset = min(self.log_scroll_offset + 1, max_scroll)
                self.force_redraw()
            elif key.name == "KEY_DOWN":
                # Scroll down (show newer logs)
                self.log_scroll_offset = max(self.log_scroll_offset - 1, 0)
                self.force_redraw()
            elif key.name == "KEY_PGUP":
                # Page up (scroll by full page)
                self.log_scroll_offset = min(
                    self.log_scroll_offset + available_height, max_scroll
                )
                self.force_redraw()
            elif key.name == "KEY_PGDOWN":
                # Page down (scroll by full page)
                self.log_scroll_offset = max(
                    self.log_scroll_offset - available_height, 0
                )
                self.force_redraw()
            elif key.name == "KEY_HOME":
                # Jump to beginning (oldest logs)
                self.log_scroll_offset = max_scroll
                self.force_redraw()
            elif key.name == "KEY_END":
                # Jump to end (newest logs)
                self.log_scroll_offset = 0
                self.force_redraw()

    def _create_fullscreen_log_frame(self):
        """Create a fullscreen view of the log output with scrolling support."""
        width, height = self._get_terminal_size()
        frame = []

        # Create top border using the same style as main dashboard
        # For fullscreen, we don't need the middle divider, so create a simple top border
        top_border = "╔" + "═" * (width - 2) + "╗"

        # Calculate scroll info
        total_logs = len(self.log_buffer)
        available_height = height - 2  # Subtract top and bottom border lines
        max_scroll = max(0, total_logs - available_height)

        # Create title with scroll position indicator
        if total_logs > available_height:
            # Show position in scrollable content
            current_position = total_logs - self.log_scroll_offset
            scroll_info = f" [{current_position}/{total_logs}] "
            title = f" LOG VIEW {scroll_info}(↑↓ scroll, PgUp/PgDn page, Home/End jump, L return) "
        else:
            title = " LOG VIEW (Press 'L' to return to dashboard) "

        # The title lands in frame[0], which everything downstream measures
        # itself against, so normalize it before splicing.
        title = self.text_utils.normalize_cells(title)
        title_start = (width - len(title)) // 2
        if title_start > 0 and title_start + len(title) < width - 1:
            top_border = (
                top_border[:title_start]
                + title
                + top_border[title_start + len(title) :]
            )
        frame.append(top_border)

        # Calculate content width (accounting for left and right borders)
        content_width = width - 4  # "║ " on left and " ║" on right

        # Get recent log entries (they're already in chronological order in the buffer)
        log_entries = list(self.log_buffer)

        # Apply scrolling offset
        if len(log_entries) > available_height:
            # Calculate which logs to show based on scroll offset
            # log_scroll_offset=0 means showing the most recent (bottom)
            # log_scroll_offset=max means showing the oldest (top)
            start_idx = len(log_entries) - available_height - self.log_scroll_offset
            end_idx = len(log_entries) - self.log_scroll_offset

            # Ensure indices are within bounds
            start_idx = max(0, start_idx)
            end_idx = min(len(log_entries), end_idx)

            visible_logs = log_entries[start_idx:end_idx]

            # Pad if necessary (shouldn't happen with proper calculation)
            if len(visible_logs) < available_height:
                visible_logs = visible_logs + [""] * (
                    available_height - len(visible_logs)
                )
        else:
            # If we have fewer logs than screen space, pad at the top with empty lines
            visible_logs = [""] * (available_height - len(log_entries)) + log_entries

        # Add each log line to the frame with proper borders and padding.
        # Measure in terminal columns, not str length: a log line carrying a
        # tab or an emoji is wider than len() thinks, and eyeballing it with
        # len() is what used to push the right rail off the edge.
        for log_line in visible_logs:
            cells = self.text_utils.normalize_cells(log_line)
            if len(cells) > content_width:
                formatted_line = cells[: content_width - 3] + "..."
            else:
                formatted_line = cells.ljust(content_width)

            # Add borders and 2-char buffer on the left
            frame.append(f"║ {formatted_line} ║")

        # Add bottom border
        bottom_border = "╚" + "═" * (width - 2) + "╝"
        frame.append(bottom_border)

        return frame

    def _draw_freeze_banner(self, frozen: bool) -> None:
        """Write the freeze state onto the bottom border, once.

        On the border row rather than in the panel, because the point of
        freezing is that the rows someone is selecting do not get written to.
        Wrapped in its own try: a dashboard that crashed while announcing a
        freeze would be a poor trade for the feature.
        """
        try:
            width, height = self._get_terminal_size()
            label = (
                " FROZEN - press 'f' to resume "
                if frozen
                else "═" * len(" FROZEN - press 'f' to resume ")
            )
            col = max(2, (width - len(label)) // 2)
            print(
                f"\033[{height};{col + 1}H{self.term.white}{label}",
                end="",
                file=self.dashboard_output,
            )
            self.dashboard_output.flush()
        except Exception:
            pass

    def _run_dashboard(self):
        """Main dashboard rendering loop."""
        frames = 0
        try:
            with managed_terminal(self.term, self.terminal_manager):
                while self.running:
                    try:
                        # Belt and braces: rewrite the whole screen every ~30s.
                        # correct_borders() already guarantees the frame itself
                        # is sane, but nothing stops another process writing to
                        # our terminal. This heals that without a visible clear.
                        frames += 1
                        if frames % 300 == 0 and not self.frozen:
                            self.resync_screen()

                        # Check for keyboard input (non-blocking)
                        key = self.term.inkey(timeout=0.01)
                        if key:
                            self._handle_keyboard_input(key)

                        # Frozen: write nothing at all. Logs still accumulate in
                        # the buffer and every metric still updates; only the
                        # screen is held still, so a selection stays selectable.
                        if self.frozen:
                            time.sleep(0.1)
                            continue

                        # Check for inactivity
                        inactive_time = self.activity_monitor.check_inactivity()
                        if inactive_time:
                            # Just note it internally, don't break the display
                            pass

                        # Render either fullscreen log or normal dashboard
                        if self.fullscreen_log_mode:
                            new_frame = self._create_fullscreen_log_frame()
                        else:
                            new_frame = self._create_frame()

                        # correct_borders() inside _update_screen repairs the
                        # frame; if it arrived misaligned we also resync the
                        # screen, since the previous frame may have shipped
                        # broken before the repair existed.
                        if not self.frame_builder.check_border_alignment(new_frame):
                            self.resync_screen()
                        self._update_screen(new_frame)
                        time.sleep(0.1)
                    except Exception as e:
                        # Don't just log dashboard errors - they might indicate a deeper problem
                        error_msg = f"Dashboard rendering error: {str(e)}"
                        self.add_log(error_msg)
                        # If we get repeated dashboard errors, something is seriously wrong
                        self.crash_with_error(f"Dashboard crashed with: {error_msg}")
                        return
        finally:
            # After exiting fullscreen mode, print any stored error
            if self.error_message:
                print(self.error_message, file=self.original_stderr)
