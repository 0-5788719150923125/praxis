from functools import partial

from praxis import registry
from praxis.dense.arc import ArcGLU
from praxis.dense.base import BaseDense
from praxis.dense.capsule import HarmonicCapsules
from praxis.dense.eml import EMLTree
from praxis.dense.glu import GatedLinearMLP
from praxis.dense.kan import KolmogorovArnoldNetwork
from praxis.dense.mlp import MultiLayerPerceptron
from praxis.dense.peer import ParameterEfficientExpertRetrieval
from praxis.dense.poly import PolynomialExpansionMLP
from praxis.dense.scatter import ScatterMLP
from praxis.dense.spline import SplineNetwork
from praxis.registry import Entry

registry.declare(
    "dense",
    title="Feedforward experts",
    doc=(
        (
            "How a block's feedforward path is realized: MLP, GLU, KAN, polynomial, "
            "scatter, PEER, ... Entries are feedforward structure only; the activation a "
            "feedforward gates through is set on ``--activation-type``, where the run's "
            "Arguments card shows it."
        )
    ),
    entries={
        "mlp": MultiLayerPerceptron,
        "glu": GatedLinearMLP,
        "arc": ArcGLU,
        "poly": PolynomialExpansionMLP,
        "scatter": ScatterMLP,
        "kan": KolmogorovArnoldNetwork,
        "peer": ParameterEfficientExpertRetrieval,
        "peer_glu": Entry(
            partial(ParameterEfficientExpertRetrieval, glu=True),
            (
                "PEER with gated experts: each retrieved expert becomes a GLU (``up_e "
                "* (act(x . gate_e) * (x . down_e))``) instead of a rank-1 projection. "
                "The third bank row per expert is paid for out of the expert count, "
                "not the parameter budget, so this trades bank breadth for per-expert "
                "expressiveness at a matched size."
            ),
        ),
        "peer_glu_single_head": Entry(
            partial(ParameterEfficientExpertRetrieval, glu=True, num_heads=1),
            (
                "peer_glu with one retrieval head, whatever ``num_heads`` says. PEER "
                "otherwise takes its retrieval heads, key width and ``up`` init scale "
                "from the attention's head count, so this is what lets the attention "
                "split into more heads while the feedforward stays exactly as it was "
                "at ``num_heads: 1``."
            ),
        ),
        "peer_continuous": Entry(
            partial(ParameterEfficientExpertRetrieval, continuous=True),
            (
                "PEER whose experts enter and leave the picks at weight 0: each weight is "
                "the sigmoid score times the expert's lead over the first one left out, "
                "as a share of the leader's lead. The output then moves continuously "
                "with the input, which a loop solved to its fixed point needs. Size the "
                "bank with ``--expert-bank``."
            ),
        ),
        "peer_held": Entry(
            partial(ParameterEfficientExpertRetrieval, continuous=True, held=True),
            (
                "peer_continuous that picks its experts at a forward's first loop and "
                "after 1, 2, 4, 8, 16, ... loops, and holds them in between, each "
                "scored again by every loop's query. Between picks a loop is then a "
                "smooth function of its state, which a solve to a fixed point needs: "
                "picked at every loop, a fifth of the picks were still changing at "
                "the last."
            ),
        ),
        "peer_held_glu": Entry(
            partial(
                ParameterEfficientExpertRetrieval, continuous=True, held=True, glu=True
            ),
            (
                "peer_held with gated experts: each held expert is a GLU, its "
                "activated gate times a linear value, with a third bank for the gate. "
                "At a fixed ``--expert-bank`` the banks grow by half."
            ),
        ),
        "eml_tree": EMLTree,
        "spline": SplineNetwork,
        "capsule_harmonic": HarmonicCapsules,
    },
)
