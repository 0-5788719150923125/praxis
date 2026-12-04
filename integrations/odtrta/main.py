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

Until odtrta is published it comes from a local checkout: the installed
package if there is one, else ``--odtrta-path`` (default ``../odtrta`` beside
this repository).
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from praxis.integrations.base import BaseIntegration, IntegrationSpec

MODES_HELP = "probe, fixed, loss, progress or factored"


def _ensure_odtrta(path: Optional[str]) -> str:
    """Import odtrta, from a local checkout if it isn't installed."""
    try:
        import odtrta

        return odtrta.__file__
    except ImportError:
        pass
    repo = Path(__file__).resolve().parents[2]
    root = Path(path).expanduser() if path else repo.parent / "odtrta"
    if not (root / "odtrta" / "__init__.py").exists():
        raise RuntimeError(
            f"odtrta is not installed and there is no checkout at {root}. "
            "Pass --odtrta-path, or pip install -e the checkout."
        )
    # Appended, not prepended: the checkout has its own tests/ package, which
    # must not shadow this repository's.
    sys.path.append(str(root))
    import odtrta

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
            default=None,
            help=(
                f"Generated arithmetic from odtrta, steered by the model's results: {MODES_HELP}. "
                "'probe' only measures; the others add it to training under that odtrta teacher."
            ),
        )
        group.add_argument(
            "--odtrta-path",
            type=str,
            default=None,
            exclude_hash=True,
            help="Local odtrta checkout, used when the package isn't installed (default: ../odtrta beside this repo)",
        )

    def initialize(
        self,
        args: Any,
        cache_dir: str,
        ckpt_path: Optional[str] = None,
        truncated_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        mode = getattr(args, "odtrta", None)
        if not mode:
            return {}
        where = _ensure_odtrta(getattr(args, "odtrta_path", None))
        from odtrta.teacher import TEACHERS

        modes = ("probe", *sorted(TEACHERS))
        if mode not in modes:
            raise ValueError(f"--odtrta {mode!r}: expected one of {', '.join(modes)}")
        self.settings = {
            "mode": mode,
            "seed": int(getattr(args, "seed", None) or 0),
            "block_size": int(args.block_size),
            "batch_size": int(args.batch_size),
        }
        self._initialized = True
        print(f"[ODTRTA] mode={mode}, from {Path(where).parent}")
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
