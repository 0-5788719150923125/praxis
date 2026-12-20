"""Tests for praxis/fast_weights/base.py: what a new kind of fast weights has to bring."""

import pytest
import torch
from torch import nn

from praxis import PraxisConfig, PraxisForCausalLM, registry
from praxis.fast_weights import FastWeights
from praxis.fast_weights.cluster_weights import ClusterWeights
from praxis.fast_weights.hinge_weights import HingeWeights
from praxis.metrics.fast_weights_probe import fast_weights_costs


class RunningMean(FastWeights):
    """Every position reads the mean of the inputs up to it."""

    def __init__(self, config):
        super().__init__()
        self.output = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def read(self, hidden_states):
        count = torch.arange(1, hidden_states.shape[1] + 1).view(1, -1, 1)
        return self.output(self._input.cumsum(1) / count)

    def get_metrics(self):
        return {"fast_weights/read_size": 1.0}


@pytest.fixture
def running_mean():
    kinds = registry.namespace("fast_weights")
    registry.register("fast_weights", "running_mean", RunningMean)
    yield "running_mean"
    del kinds["running_mean"]


@pytest.mark.parametrize(
    "name,kind", [("hinge_weights", HingeWeights), ("cluster_weights", ClusterWeights)]
)
def test_each_kind_has_a_namespace_and_fast_weights_offers_all_of_it(name, kind):
    own, every = registry.namespace(name), registry.namespace("fast_weights")
    for key, value in own.items():
        assert registry.unwrap(value)[0] is kind
        assert every[key] is value and every.describe(key) == own.describe(key)
    assert issubclass(kind, FastWeights)


def test_a_new_kind_runs_and_is_priced_with_no_other_change(running_mean):
    torch.manual_seed(0)
    model = PraxisForCausalLM(
        PraxisConfig(
            vocab_size=64,
            hidden_size=32,
            embed_size=32,
            num_heads=4,
            depth=4,
            num_layers=1,
            decoder_type="sequential",
            block_type="transformer",
            attention_type="self_attention",
            halting_type="equilibrium",
            fast_weights=running_mean,
        )
    ).train()
    kind = model.decoder.fast_weights
    assert kind.cache is None and kind.effort is None
    ids = torch.randint(1, 64, (2, 16))
    model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
    assert kind.output.weight.grad.abs().sum() > 0
    assert kind._input is None  # let go of when the forward ends
    assert model.decoder.get_metrics()["fast_weights/read_size"] == 1.0
    costs = fast_weights_costs(model.eval(), ids)
    assert set(costs) == {"val_fast_weights_swap"}
    assert costs["val_fast_weights_swap"] != 0 and not kind.off
