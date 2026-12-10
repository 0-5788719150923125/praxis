"""The progress bar for runs without the dashboard, and the console it prints to."""

from typing import Any, Optional

from praxis.callbacks.progress import ProgressBar


class PrintingProgressBar(ProgressBar):
    """Progress bar that prints status lines in a terminal or a Jupyter cell."""

    def __init__(self, refresh_rate: int = 1, process_position: int = 0, leave=True):
        super().__init__(refresh_rate, process_position, leave)
        self._is_jupyter = self._check_jupyter()
        self._output_div = None

    @staticmethod
    def _check_jupyter() -> bool:
        try:
            from IPython import get_ipython

            return get_ipython().__class__.__name__ == "ZMQInteractiveShell"
        except Exception:
            return False

    @staticmethod
    def _escape_html(text: str) -> str:
        """Escape HTML special characters while preserving whitespace."""
        import html

        escaped = html.escape(str(text))
        escaped = escaped.replace("\n", "<br>")
        return escaped.replace("  ", "&nbsp;&nbsp;")

    def print(self, *args: Any, sep: str = " ", **kwargs: Any) -> None:
        """Print one status update; dropped while no bar is running."""
        if self.active_bar() is None:
            return
        message = sep.join(map(str, args))
        if not self._is_jupyter:
            super().print(message)
            return

        from IPython.display import HTML, display

        safe_message = self._escape_html(message)
        if self._output_div is None:
            self._output_div = display(
                HTML('<div id="custom-output" style="white-space: pre-wrap;"></div>'),
                display_id=True,
            )
        self._output_div.update(
            HTML(
                '<div id="custom-output" style="white-space: pre-wrap;">'
                f"{safe_message}</div>"
            )
        )


def create_printing_progress_bar(
    process_position: int = 0,
    leave: bool = True,
    use_dashboard: bool = False,
    refresh_rate: int = 1,
) -> Optional[PrintingProgressBar]:
    """The progress bar, or None when the dashboard owns the screen."""
    if use_dashboard:
        return None
    return PrintingProgressBar(refresh_rate, process_position, leave)
