"""Muon param-splitting + CompositeOptimizer (Muon body / secondary classifier).

The invariants here guard the two things that historically broke Muon: it
must never orthogonalize an embedding or the classifier (the vocab-facing
params route to the secondary/AdamW), and the secondary's learning rate must
survive the cosine scheduler's per-group flattening as a fixed ratio.
"""

import math
from types import SimpleNamespace

import torch
import torch.nn as nn

from praxis.optimization import (
    CompositeOptimizer,
    _create_muon,
    _split_muon_params,
    get_optimizer_profile,
)


class TinyLM(nn.Module):
    """Minimal LM-shaped model: an embedding and classifier share a vocab dimension;
    the two interior linears are the only Muon-eligible matrices."""

    def __init__(self, vocab=50, hidden=16, tie=False):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab, max_position_embeddings=128)
        self.embed = nn.Embedding(vocab, hidden)
        self.h1 = nn.Linear(hidden, hidden)
        self.h2 = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.classifier = nn.Linear(hidden, vocab, bias=False)
        if tie:
            self.classifier.weight = self.embed.weight

    def forward(self, x):
        return self.classifier(self.norm(self.h2(self.h1(self.embed(x)))))


def _names(model, params):
    by_id = {id(p): n for n, p in model.named_parameters()}
    return sorted(by_id[id(p)] for p in params)


# --------------------------------------------------------------------------
# Param split: only interior >=2D matrices reach Muon
# --------------------------------------------------------------------------


def test_split_keeps_embeddings_and_classifier_off_muon():
    model = TinyLM()
    muon, adamw = _split_muon_params(model)
    assert _names(model, muon) == ["h1.weight", "h2.weight"]
    # embeddings, classifier (vocab dim), norm weight/bias, and linear biases all go
    # to the secondary/AdamW group.
    adamw_names = _names(model, adamw)
    for n in ("embed.weight", "classifier.weight", "norm.weight", "norm.bias"):
        assert n in adamw_names


def test_split_routes_tied_weight_to_adamw():
    # A tied embed/classifier shares one tensor with a vocab dimension: it must land
    # on AdamW, never Muon.
    model = TinyLM(tie=True)
    muon, adamw = _split_muon_params(model)
    assert "embed.weight" in _names(model, adamw)
    assert all("embed" not in n and "classifier" not in n for n in _names(model, muon))


class ByteClassifier(nn.Module):
    """A classifier sized to its own vocabulary, as a byte-latent encoder's is."""

    vocab_facing = ("centers", "scorer")

    def __init__(self, vocab=24, hidden=16, period=24):
        super().__init__()
        self.vocab_size = vocab
        self.hidden_size = hidden
        self.centers = nn.Parameter(torch.randn(vocab, hidden))
        self.scorer = nn.Linear(hidden, vocab, bias=False)
        # Shares the vocabulary's size without facing it (a sequence period).
        self.field = nn.Parameter(torch.randn(period, 4))


class ByteLM(nn.Module):
    def __init__(self, config_vocab=50, vocab=24, hidden=16):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=config_vocab, hidden_size=hidden)
        self.embed = nn.Embedding(vocab, hidden)
        self.bank = nn.EmbeddingBag(32, hidden)
        self.h1 = nn.Linear(hidden, hidden)
        self.classifier = ByteClassifier(vocab, hidden)


def test_split_finds_a_classifier_sized_to_its_own_vocabulary():
    """The config's vocab_size is not the byte classifier's: its declared
    scorers still leave the matrix path, and a tensor that merely shares the
    size stays."""
    model = ByteLM()
    muon, adamw = _split_muon_params(model)
    adamw_names = _names(model, adamw)
    for n in (
        "classifier.centers",
        "classifier.scorer.weight",
        "embed.weight",
        "bank.weight",
    ):
        assert n in adamw_names, n
    assert _names(model, muon) == ["classifier.field", "h1.weight"]


class _Halve(nn.Module):
    """Stores a weight as half its rows, as the ghost transforms do."""

    def forward(self, x):
        return torch.cat([x, x], dim=0)

    def right_inverse(self, w):
        return w[: w.shape[0] // 2]


def test_split_reads_parametrized_weights_by_their_logical_shape():
    from torch.nn.utils import parametrize

    model = ByteLM()
    parametrize.register_parametrization(model.classifier.scorer, "weight", _Halve())
    parametrize.register_parametrization(model.embed, "weight", _Halve())
    muon, adamw = _split_muon_params(model)
    adamw_names = _names(model, adamw)
    assert "classifier.scorer.parametrizations.weight.original" in adamw_names
    assert "embed.parametrizations.weight.original" in adamw_names
    assert _names(model, muon) == ["classifier.field", "h1.weight"]


class Borrowing(nn.Module):
    """A classifier that keeps a reference to the encoder, as BaseClassifier
    does, with a byte vocabulary the same size as the width."""

    vocab_facing = ("scorer",)

    def __init__(self, encoder, width=16):
        super().__init__()
        self.vocab_size = width
        self.hidden_size = width
        self._encoder = encoder
        self.scorer = nn.Linear(width, width, bias=False)


class SquareByteLM(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=4096, hidden_size=width)
        self.encoder = nn.Sequential(nn.Linear(width, width), nn.Linear(width, width))
        self.classifier = Borrowing(self.encoder, width)


def test_split_ignores_what_a_classifier_borrows():
    """With vocab 256 = width 256 every square matrix looked like a scorer, and
    the classifier's parameters included the encoder it borrows: beta's six
    encoder projections went to Lion. Roles are declared, not inferred."""
    model = SquareByteLM()
    muon, adamw = _split_muon_params(model)
    assert _names(model, muon) == ["encoder.0.weight", "encoder.1.weight"]
    assert "classifier.scorer.weight" in _names(model, adamw)


class HeadLM(nn.Module):
    """A foreign-style model: an undeclared head found through the HF API."""

    def __init__(self, width=16):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=width, hidden_size=width)
        self.body = nn.Linear(width, width)
        self.lm_head = nn.Linear(width, width, bias=False)

    def get_output_embeddings(self):
        return self.lm_head


def test_split_takes_the_output_embeddings():
    model = HeadLM()
    muon, adamw = _split_muon_params(model)
    assert _names(model, muon) == ["body.weight"]
    assert "lm_head.weight" in _names(model, adamw)


def test_split_names_an_undeclared_vocab_matrix(capsys):
    """TinyLM's classifier declares nothing; its unambiguous vocab dimension
    keeps it off Muon, and the log names it so it gets declared."""
    model = TinyLM()
    _, adamw = _split_muon_params(model)
    assert "classifier.weight" in _names(model, adamw)
    assert "classifier.weight" in capsys.readouterr().out


# --------------------------------------------------------------------------
# Weight decay follows WD_BAN_LIST under schedule-free
# --------------------------------------------------------------------------


def _step_with_zero_grads(model, optimizer):
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    return {n: not torch.equal(before[n], p) for n, p in model.named_parameters()}


def test_schedule_free_keeps_banned_params_undecayed():
    """The wrapper used to take the largest base decay and apply it to every
    parameter at z, norms and biases included."""
    from praxis.optimization import get_optimizer

    profile, _ = get_optimizer_profile("AdamW")
    model = TinyLM()
    opt = get_optimizer(model, wrappers=["schedule_free"], **profile)
    moved = _step_with_zero_grads(model, opt)
    assert moved["h1.weight"]  # decayed
    for n in ("norm.weight", "norm.bias", "h1.bias", "embed.weight"):
        assert not moved[n], n


def test_schedule_free_muon_keeps_banned_params_undecayed():
    from praxis.optimization import get_optimizer

    profile, _ = get_optimizer_profile("Muon")
    model = TinyLM()
    opt = get_optimizer(model, wrappers=["schedule_free"], **profile)
    moved = _step_with_zero_grads(model, opt)
    assert moved["h1.weight"]
    for n in ("norm.weight", "norm.bias", "embed.weight"):
        assert not moved[n], n


class CoefficientLM(TinyLM):
    """TinyLM with a 2D grid declared as basis coefficients, like a harmonic
    field's amplitudes."""

    coefficients = ("grid",)

    def __init__(self):
        super().__init__()
        self.grid = nn.Parameter(torch.randn(8, 16))


def test_coefficient_grid_stays_off_muon():
    """A coefficient grid is 2D but not a linear map: Muon must not
    orthogonalize it."""
    model = CoefficientLM()
    muon, secondary = _split_muon_params(model)
    assert "grid" not in _names(model, muon)
    assert "grid" in _names(model, secondary)


def test_coefficient_grid_is_never_decayed():
    """Weight decay would pull the grid, the size of the signal it encodes, to
    zero. Checked on the Muon composite and on a plain optimizer."""
    from praxis.optimization import get_optimizer

    for name in ("Muon", "AdamW"):
        profile, _ = get_optimizer_profile(name)
        model = CoefficientLM()
        opt = get_optimizer(model, wrappers=["schedule_free"], **profile)
        moved = _step_with_zero_grads(model, opt)
        assert moved["h1.weight"], name
        assert not moved["grid"], name


def test_coefficient_grid_skips_gradient_centralization():
    """Lion's gradient centralization would remove each row's mean gradient,
    forbidding a uniform shift along a grid row."""
    profile, _ = get_optimizer_profile("Muon")
    model = CoefficientLM()
    opt = _create_muon(model, **profile)
    grid = model.grid
    group = next(
        g for g in opt.secondary.param_groups if any(p is grid for p in g["params"])
    )
    assert group.get("use_gc") is False


def test_schedule_free_average_ignores_the_lr():
    """With r=0 each iterate's Polyak weight is lr_max**power, flat in the
    step; upstream raised the step to the lr, leaning late."""
    from praxis.optimization.indexed_state import IndexedScheduleFree

    opt = IndexedScheduleFree(
        torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.5), r=0
    )
    group = opt.param_groups[0]
    group["step"] = 1
    first = opt.average_weight(group)
    group["step"] = 10_000
    assert opt.average_weight(group) == first


# --------------------------------------------------------------------------
# _create_muon: internal AdamW vs composite secondary
# --------------------------------------------------------------------------


def test_create_muon_internal_adamw_without_secondary():
    profile, _ = get_optimizer_profile("Muon")
    profile["secondary_optimizer"] = None
    opt = _create_muon(TinyLM(), **profile)
    assert type(opt).__name__ == "Muon"


def test_create_muon_builds_composite_with_secondary():
    profile, _ = get_optimizer_profile("Muon")  # secondary_optimizer="Lion"
    opt = _create_muon(TinyLM(), **profile)
    assert isinstance(opt, CompositeOptimizer)
    assert type(opt.primary).__name__ == "Muon"
    assert type(opt.secondary).__name__ == "Lion"


def test_muon_orthogonalizes_in_fp32_off_cuda():
    """bf16 Newton-Schulz is a tensor-core speedup; a CPU without bf16 matmul
    units emulates it, 10-70x slower than fp32. Off CUDA, a Muon step makes no
    half-precision tensor, in whichever module the installed release keeps its
    Newton-Schulz, and a caller's explicit dtype still wins."""
    import sys

    from torch.overrides import TorchFunctionMode

    from praxis.optimization import NEWTON_SCHULZ, _newton_schulz_by_device

    class HalfPrecision(TorchFunctionMode):
        seen = set()

        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, (tuple, list)) else (out,):
                if isinstance(t, torch.Tensor) and t.dtype in (torch.bfloat16, torch.float16):
                    self.seen.add(getattr(func, "__name__", str(func)))
            return out

    model = TinyLM()
    profile, _ = get_optimizer_profile("Muon")
    opt = _create_muon(model, **profile)
    _newton_schulz_by_device()  # idempotent: never wraps its own wrapper
    model(torch.randint(0, 50, (2, 8))).sum().backward()
    with HalfPrecision() as mode:
        opt.step()
    assert not mode.seen

    copies = [
        vars(module)[name]
        for module_name, module in list(sys.modules.items())
        if module_name.startswith("pytorch_optimizer") and module is not None
        for name in NEWTON_SCHULZ
        if callable(vars(module).get(name))
    ]
    assert copies and all(getattr(f, "by_device", False) for f in copies)
    assert copies[0](torch.randn(8, 4), dtype=torch.bfloat16).dtype == torch.bfloat16


def test_muon_scales_lr_by_keller_rule_in_any_release():
    """pytorch_optimizer swapped which rule ``use_adjusted_lr=True`` means in
    4.x; the profile names the rule and the flag is read off the library. On a
    1024x256 matrix Keller's rule doubles the LR, Moonlight's multiplies it by
    6.4."""
    from pytorch_optimizer.optimizer.muon import get_adjusted_lr

    from praxis.optimization import _adjusted_lr_flag

    assert math.isclose(get_adjusted_lr(1.0, (1024, 256), _adjusted_lr_flag("keller")), 2.0)
    assert math.isclose(get_adjusted_lr(1.0, (1024, 256), _adjusted_lr_flag("moonlight")), 6.4)
    profile, _ = get_optimizer_profile("Muon")
    opt = _create_muon(TinyLM(), **profile)
    flags = {g["use_adjusted_lr"] for g in opt.primary.param_groups}
    assert flags == {_adjusted_lr_flag("keller")}



def test_overrides_lay_over_the_profile():
    profile, _ = get_optimizer_profile("Muon", overrides={"lr": 0.005, "ns_steps": 6})
    assert profile["lr"] == 0.005 and profile["ns_steps"] == 6
    assert profile["momentum"] == get_optimizer_profile("Muon")[0]["momentum"]
    opt = _create_muon(TinyLM(), **profile)
    assert {g["ns_steps"] for g in opt.primary.param_groups} == {6}


def test_overrides_reach_the_secondary():
    profile, _ = get_optimizer_profile("Muon", overrides={"secondary": {"lr": 1e-4}})
    opt = _create_muon(TinyLM(), **profile)
    assert math.isclose(opt.secondary_lr_ratio, 1e-4 / profile["lr"])


def test_yaml_exponents_override_as_numbers():
    """YAML 1.1 reads 1e-4 (no decimal point) as a string."""
    profile, _ = get_optimizer_profile("Muon", overrides={"secondary": {"lr": "1e-4"}})
    assert profile["secondary"] == {"lr": 1e-4}


def test_a_misspelled_override_is_refused():
    """pytorch_optimizer drops unknown kwargs, so a typo would fork the run's
    hash and change nothing else."""
    import pytest

    with pytest.raises(ValueError, match="momentun"):
        get_optimizer_profile("Muon", overrides={"momentun": 0.9})
    with pytest.raises(ValueError, match="no secondary"):
        get_optimizer_profile("AdamW", overrides={"secondary": {"lr": 1e-4}})


def test_resolved_optimizer_names_the_secondary():
    from praxis.optimization import resolve_optimizer

    muon = resolve_optimizer("Muon", {"secondary": {"lr": 1e-4}})
    assert muon["secondary"]["optimizer_name"] == "Lion"
    assert muon["secondary"]["lr"] == 1e-4
    assert "secondary" not in resolve_optimizer("AdamW")
    assert resolve_optimizer("LionGeo")["secondary"]["optimizer_name"] == "Lion"
