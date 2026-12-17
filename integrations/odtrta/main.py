"""odtrta: a dataset that is a program, steered by what the model gets right.

``--odtrta MODE`` turns it on. Every mode probes held-out documents at each
validation; every mode but ``probe`` also adds odtrta to the training mix,
with the named odtrta teacher deciding what gets generated:

- ``probe`` - measure only; nothing enters training. A control with the
  same held-out measurements as the trained modes.
- ``fixed`` - every training cell equally often (no steering).
- ``loss`` - tasks weighted by their answer loss.
- ``progress`` - tasks weighted by learning progress.
- ``factored`` - a low-rank model of the learner over every cell coordinate,
  sampling where it predicts progress.

The package comes from https://github.com/0-5788719150923125/odtrta, which
this integration's pyproject.toml installs the first time the flag is set.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from praxis.integrations.base import BaseIntegration, IntegrationSpec

MODES_HELP = "probe, fixed, loss, progress or factored"
DEFAULT_MODE = "factored"


SOURCE = "https://github.com/0-5788719150923125/odtrta"


def _ensure_odtrta() -> str:
    """Where the installed odtrta package lives."""
    try:
        import odtrta
    except ImportError:
        raise RuntimeError(
            f"odtrta is not installed: pip install git+{SOURCE} "
            "(or pip install -e a checkout of it)"
        ) from None
    return odtrta.__file__


class Integration(BaseIntegration):
    def __init__(self, spec: IntegrationSpec):
        super().__init__(spec)
        self.settings: Dict[str, Any] = {}
        self.session = None

    def add_cli_args(self, parser) -> None:
        group = next((g for g in parser._action_groups if g.title == "data"), None)
        if group is None:
            group = parser.add_argument_group("data")
        group.add_argument(
            "--odtrta",
            type=str,
            nargs="?",
            const=DEFAULT_MODE,
            default=None,
            help=(
                f"Adds the odtrta dataset ({SOURCE}): generated arithmetic with tool calls, "
                f"steered by the model's results. Teachers: {MODES_HELP} "
                f"(bare: {DEFAULT_MODE}). 'probe' only measures; the others add it to training "
                "under that odtrta teacher."
            ),
        )
        group.add_argument(
            "--odtrta-search",
            type=str,
            nargs="?",
            const="dissonance",
            default=None,
            help=(
                "At each validation, nudge every Snake-family activation's frequencies and keep a "
                "step only if odtrta's held-out answers improve twice (integrations/odtrta/search.py). "
                "Also logs best-of-N sampling against greedy. Modes: dissonance (bare: dissonance). "
                f"Turns on --odtrta {DEFAULT_MODE} when --odtrta is not given."
            ),
        )

    def initialize(
        self,
        args: Any,
        cache_dir: str,
        ckpt_path: Optional[str] = None,
        truncated_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        mode = getattr(args, "odtrta", None)
        if not mode and getattr(args, "odtrta_search", None):
            # The search's judge is odtrta's held-out stream.
            mode = DEFAULT_MODE
        if not mode:
            return {}
        where = _ensure_odtrta()
        from odtrta.teacher import TEACHERS

        modes = ("probe", *sorted(TEACHERS))
        if mode not in modes:
            raise ValueError(f"--odtrta {mode!r}: expected one of {', '.join(modes)}")
        self.settings = {
            "mode": mode,
            "seed": int(getattr(args, "seed", None) or 0),
            "block_size": int(args.block_size),
            "batch_size": int(args.batch_size),
            "search": getattr(args, "odtrta_search", None),
        }
        if self.settings["search"]:
            from .search import SEARCH_MODES

            if self.settings["search"] not in SEARCH_MODES:
                raise ValueError(
                    f"--odtrta-search {self.settings['search']!r}: expected one of {', '.join(SEARCH_MODES)}"
                )
        self._initialized = True
        search = f", search={self.settings['search']}" if self.settings["search"] else ""
        print(f"[ODTRTA] mode={mode}{search}, from {Path(where).parent}")
        return {}

    def provide_dataset(self, tokenizer: Any, seed: int, config: Optional[Any] = None, *args) -> Optional[Any]:
        if not self._initialized:
            return None
        from .dataset import OdtrtaDataset
        from .session import Session

        if self.session is None:
            s = self.settings
            self.session = Session(s["mode"], s["seed"], tokenizer, s["block_size"])
        return None if self.settings["mode"] == "probe" else OdtrtaDataset(self.session)

    def provide_metric_charts(self) -> List[Dict[str, Any]]:
        from .charts import CHARTS

        return CHARTS

    def provide_callbacks(self, args: Any, run_dir: str) -> List[Any]:
        if not self._initialized:
            return []
        from .callback import OdtrtaCallback

        return [OdtrtaCallback(self.settings, self, run_dir)]
