"""The parameter treemap: counts credited to Praxis classes, sparse by rule."""

import torch.nn as nn

from praxis.configuration import PraxisConfig
from praxis.dense.peer import ParameterEfficientExpertRetrieval
from praxis.embeddings.byte import ByteEmbedding
from praxis.metrics.descriptions import get_metric_descriptions
from praxis.metrics.parameters import (
    PARAMETER_DEFAULTS,
    PARAMETER_METRIC_DESCRIPTIONS,
    parameter_rows,
    parameter_snapshot,
)
from praxis.web.snapshots import _recipe_classifier_snapshots


class _Config:
    vocab_size = 32
    embed_size = 8
    hidden_size = 8


class _Model(nn.Module):
    """A token table, a dense projection, and a lazy layer not yet built."""

    def __init__(self, tie=False):
        super().__init__()
        self.embeddings = ByteEmbedding(_Config())
        self.project = nn.Linear(8, 8)
        self.pending = nn.LazyLinear(4)
        self.head = nn.Linear(8, 32, bias=False)
        if tie:
            self.head.weight = self.embeddings.tokens.weight


def _rows(model):
    return {r["path"]: r for r in parameter_rows(model)}


def test_a_lookup_table_is_sparse_and_a_projection_is_dense():
    rows = _rows(_Model())
    assert rows["embeddings.tokens"]["sparse"] == 32 * 8
    assert rows["project"]["sparse"] == 0


def test_a_table_tied_to_a_dense_head_counts_once_and_as_dense():
    rows = _rows(_Model(tie=True))
    assert rows["embeddings.tokens"]["count"] == 32 * 8
    assert rows["embeddings.tokens"]["sparse"] == 0
    assert "head" not in rows


def test_parameters_are_credited_to_the_nearest_praxis_class():
    rows = _rows(_Model())
    assert rows["embeddings.tokens"]["group"] == "ByteEmbedding"
    assert rows["project"]["group"] == "_Model"


def test_a_lazy_parameter_is_left_out_until_it_exists():
    model = _Model()
    assert "pending" not in _rows(model)
    total = parameter_snapshot(model)["parameter_profile"]["total"]
    assert total == sum(
        p.numel() for n, p in model.named_parameters() if not n.startswith("pending")
    )


def test_a_peer_bank_is_one_sparse_tile():
    config = PraxisConfig()
    config.hidden_size = 32
    config.num_heads = 2
    config.activation = "gelu"
    config.dropout = 0.0
    config.expert_bank = 64

    model = nn.Sequential(ParameterEfficientExpertRetrieval(config))
    groups = {
        g["name"]: g for g in parameter_snapshot(model)["parameter_profile"]["groups"]
    }
    peer = groups["ParameterEfficientExpertRetrieval"]
    banks = sum(
        m.weight.numel()
        for m in model.modules()
        if isinstance(m, (nn.Embedding, nn.EmbeddingBag))
    )
    assert peer["sparse"] == banks
    assert 0 < peer["sparse"] < peer["count"], "the product keys are scored densely"


def test_many_classes_fold_into_one_residual_tile():
    keep = PARAMETER_DEFAULTS["max_classes"]
    classes = [
        type(f"Part{i}", (nn.Linear,), {"__module__": "praxis.x"})
        for i in range(keep + 3)
    ]
    model = nn.ModuleList([cls(4, 4) for cls in classes])
    profile = parameter_snapshot(model)["parameter_profile"]
    assert len(profile["groups"]) == keep + 1
    assert profile["groups"][-1]["residual"]
    assert sum(g["count"] for g in profile["groups"]) == profile["total"]
    assert abs(sum(g["share"] for g in profile["groups"]) - 1) < 1e-9


def test_the_card_is_declared_and_served():
    model = _Model()
    entry = get_metric_descriptions(model)["parameter_profile"]
    assert entry["snapshot"]["renderer"] == "parameter_treemap"
    assert len(PARAMETER_METRIC_DESCRIPTIONS["parameter_profile"]["description"]) <= 180
    assert "parameter_profile" in _recipe_classifier_snapshots(model)["snapshots"]
