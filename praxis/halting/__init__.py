from functools import partial

from praxis import registry
from praxis.halting.base import BaseHalting
from praxis.halting.equilibrium import FINEST, EquilibriumHalting
from praxis.halting.kl import KLDivergenceHalting
from praxis.halting.reinject import ReinjectedKLHalting
from praxis.registry import Entry

registry.declare(
    "halting",
    title="Halting / early exit",
    doc=(
        (
            "Per-token mechanisms for early exit from recurrent depth loops. A loop is one "
            "trip through all ``--num-layers`` blocks and a run has ``depth // "
            "num_layers`` of them, so halting only has something to cut when depth is at "
            "least twice num_layers. Unset always runs full depth. Only the sequential "
            "decoder consults it."
        )
    ),
    entries={
        "none": BaseHalting,
        "kl": Entry(
            KLDivergenceHalting,
            (
                "Randomized training depth centred at half the budget - the "
                "recurrent-depth paper's own setting, and the right shape while the "
                "budget is small. KL-based halting at inference."
            ),
        ),
        "kl_log": Entry(
            partial(KLDivergenceHalting, prior="log"),
            (
                "The same halting rule as ``kl`` under a training prior whose centre "
                "grows with the log of the budget rather than half of it. Meant for "
                "deep loop counts, where the linear rule flattens into something close "
                "to uniform over the range and spends most forwards on inputs that "
                "converged after three loops. Keeps the ramp (P(r=1) < P(r=2)) and "
                "makes full depth rare rather than routine; see ``LOOP_PRIORS`` in "
                "praxis/halting/kl.py for the measured curves."
            ),
        ),
        "equilibrium": Entry(
            EquilibriumHalting,
            (
                "A deep equilibrium loop: ``kl_log_reinject``'s noise start and input "
                "re-read, iterated in training and inference until the state's "
                "relative residual falls below 1e-2 or the budget runs out, with the "
                "Jacobian-free gradient through the last loop only."
            ),
        ),
        "equilibrium_confirmed": Entry(
            partial(EquilibriumHalting, patience=2),
            (
                "``equilibrium`` that stops only after two loops in a row under its "
                "1e-2 tolerance, so a loop that dips under and is moved again by the "
                "next does not end the solve."
            ),
        ),
        "equilibrium_sloped": Entry(
            partial(EquilibriumHalting, finest=FINEST, patience=2),
            (
                "``equilibrium`` with a tolerance that tightens at every loop, eased "
                "in log space from 1e-2 at the first refinement to 1e-4 at the last, "
                "so every level between is some loop's stopping point and a solve "
                "that keeps going is held to a finer standard. The solve stops only "
                "after two loops in a row under their tolerances."
            ),
        ),
        "kl_log_reinject": Entry(
            partial(ReinjectedKLHalting, prior="log"),
            (
                "Geiping et al.'s recurrence under the log prior: the state starts "
                "from noise, every step re-reads the decoder input through an adapter, "
                "and at inference each position exits on its own against a scale set "
                "by the first refinement rather than the step out of noise."
            ),
        ),
    },
)


def solves(config) -> bool:
    """Whether the config's halting profile solves its loop to a fixed point."""
    key = getattr(config, "halting_type", None)
    if not key or key not in registry.namespace("halting"):
        return False
    factory = registry.lookup("halting", key)
    target = getattr(factory, "func", factory)
    return isinstance(target, type) and issubclass(target, EquilibriumHalting)


def folds_depth(config) -> bool:
    """Whether the config's halting profile runs one function at every loop, so
    per-depth tables (activation banks, depth scaling) must not vary by loop."""
    key = getattr(config, "halting_type", None)
    if not key or key not in registry.namespace("halting"):
        return False
    factory = registry.lookup("halting", key)
    return bool(getattr(getattr(factory, "func", factory), "FOLDS_DEPTH", False))
