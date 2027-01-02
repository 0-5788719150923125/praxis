import math

import torch
from pytorch_optimizer import create_optimizer

from praxis import registry
from praxis.optimization.cautious import install as install_cautious
from praxis.optimization.composite import CompositeOptimizer
from praxis.optimization.param_counter import (
    count_model_parameters,
    count_optimizer_parameters,
    get_parameter_stats,
)
from praxis.optimization.wrappers import SequentialWrapper, wrappers_disable_schedule
from praxis.registry import Entry

# Keys Praxis reads off a profile itself, beside the optimizer's own arguments.
# ``secondary`` holds overrides for a composite's secondary profile.
PROFILE_KEYS = frozenset(
    {
        "optimizer_name",
        "wd_ban_list",
        "disable_schedule",
        "secondary_optimizer",
        "secondary_weight_decay",
        "secondary",
    }
)


def get_optimizer_profile(name="AdamW", disable_schedule=False, overrides=None):
    """The registry profile ``name`` with ``overrides`` (an experiment's
    ``optimizer_overrides``) laid over it. Returns ``(profile, disable_schedule)``."""
    profiles = {k.lower(): v for k, v in registry.namespace("optimizers").items()}
    if name.lower() not in profiles:
        raise ValueError(f"Unknown optimizer profile {name!r}")
    profile = {**profiles[name.lower()], "wd_ban_list": WD_BAN_LIST}
    if overrides:
        overrides = _numbers(overrides)
        _check_overrides(profile, overrides)
        profile.update(overrides)
    disable_schedule = profile.get("disable_schedule", disable_schedule)
    if "disable_schedule" in profile:
        del profile["disable_schedule"]
    return profile, disable_schedule


def _numbers(value):
    """Override values with numeric strings made numbers: YAML 1.1 reads
    ``1e-4`` (no decimal point) as a string, and no optimizer argument is a
    numeric string."""
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_numbers(v) for v in value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _check_overrides(profile, overrides):
    """Refuse an override key neither the profile nor its optimizer knows.
    pytorch_optimizer's constructors take ``**kwargs`` and drop what they don't
    know, so a misspelled key would change the run's hash and nothing else."""
    if not isinstance(overrides, dict):
        raise ValueError(f"optimizer_overrides must be a mapping, not {overrides!r}")
    if "secondary" in overrides:
        if not isinstance(overrides["secondary"], dict):
            raise ValueError("optimizer_overrides: secondary must be a mapping")
        if _secondary_name({**profile, **overrides}) is None:
            raise ValueError(
                f"optimizer_overrides: {profile['optimizer_name']} has no secondary "
                "optimizer to override"
            )
    accepted = (
        set(profile) | PROFILE_KEYS | _constructor_keys(profile["optimizer_name"])
    )
    unknown = sorted(set(overrides) - accepted)
    if unknown:
        raise ValueError(
            f"optimizer_overrides: {profile['optimizer_name']} takes no "
            f"{', '.join(unknown)}; it takes {', '.join(sorted(accepted))}"
        )


def _constructor_keys(optimizer_name):
    """Keyword arguments the optimizer's constructor (or create_optimizer, which
    builds the plain ones) names."""
    import inspect

    from pytorch_optimizer import load_optimizer

    if optimizer_name.lower() == "liongeo":
        from praxis.optimization.lion_geo import LionGeo as cls
    else:
        cls = load_optimizer(optimizer_name.lower())
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    keys = set()
    for fn in (cls.__init__, create_optimizer):
        keys |= {
            p.name for p in inspect.signature(fn).parameters.values() if p.kind in named
        }
    return keys - {"self", "params", "model"}


def _secondary_name(profile):
    """The composite's secondary profile, or None. LionGeo always has one; Muon
    without ``secondary_optimizer`` uses its internal AdamW, whose settings are
    the profile's own ``adamw_*`` keys."""
    name = str(profile.get("optimizer_name", "")).lower()
    if name == "liongeo":
        return profile.get("secondary_optimizer") or "Lion"
    if name == "muon":
        return profile.get("secondary_optimizer")
    return None


def resolve_optimizer(name, overrides=None):
    """Every setting this run's optimizer is built from: the profile with its
    overrides, and a composite's secondary profile with its own. Part of the run
    hash, since the optimizer decides what a run converges to."""
    profile, disable_schedule = get_optimizer_profile(name, overrides=overrides)
    profile["disable_schedule"] = disable_schedule
    secondary = _secondary_name(profile)
    if secondary:
        profile["secondary"], _ = get_optimizer_profile(
            secondary, overrides=profile.get("secondary")
        )
    return profile


def _promote_tasker_lr(optimizer, model) -> None:
    """Move tasker.raw to its own param group with a boosted LR.

    Weighted-mean loss reduction cancels most of the gradient flowing to
    the per-task weights, so the default transformer LR leaves them
    visually frozen. This splits ``raw`` off after ``create_optimizer``
    has already placed it in whichever group (it normally lands in the
    no-weight-decay group because it's 1-D). Skips silently for fixed
    weighters or when the tasker is absent.
    """
    tm = getattr(model, "tasker", None)
    raw = getattr(tm, "raw", None)
    multiplier = float(getattr(tm, "lr_multiplier", 0.0) or 0.0)
    if raw is None or multiplier <= 0 or multiplier == 1.0:
        return

    for group in optimizer.param_groups:
        for i, p in enumerate(group["params"]):
            if p is raw:
                group["params"].pop(i)
                new_group = {
                    **group,
                    "params": [raw],
                    "lr": float(group["lr"]) * multiplier,
                    "weight_decay": 0.0,
                }
                optimizer.add_param_group(new_group)
                print(
                    f"[Optimizer] tasker.raw promoted to dedicated group: "
                    f"lr={new_group['lr']:.4g} (x{multiplier:g})"
                )
                return


def _vocab_parameter_ids(model):
    """``id`` of every parameter that indexes tokens: an input or output
    embedding, a classifier's scorer or centers, a byte model's logit head.

    Found by role, never by shape. Every ``nn.Embedding``/``nn.EmbeddingBag``
    counts, as do the modules ``get_input_embeddings``/``get_output_embeddings``
    return (a foreign model's ``lm_head``), and any attribute a module names in
    its ``vocab_facing`` tuple - a submodule (all its params) or a parameter. A
    parametrized attribute (a ghost transform) counts through the factors it
    is computed from, since those are the tensors the optimizer holds.
    """
    import torch.nn as nn
    from torch.nn.utils import parametrize

    ids = set()

    def take(module):
        ids.update(id(p) for p in module.parameters())

    for m in model.modules():
        if isinstance(m, (nn.Embedding, nn.EmbeddingBag)):
            take(m)
        for name in getattr(m, "vocab_facing", ()):
            if parametrize.is_parametrized(m, name):
                take(m.parametrizations[name])
                continue
            target = getattr(m, name, None)
            if isinstance(target, nn.Module):
                take(target)
            elif isinstance(target, nn.Parameter):
                ids.add(id(target))
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try:
            module = getattr(model, getter)()
        except (AttributeError, NotImplementedError):
            continue
        if not isinstance(module, nn.Module) or module is model:
            continue
        # A composite classifier comes back whole; its parts declare themselves
        # through ``vocab_facing``, and descending into it here would reach
        # whatever it borrows (a byte-latent encoder). A parametrization is
        # the leaf's own weight, not a part.
        if all(name == "parametrizations" for name, _ in module.named_children()):
            take(module)
    return ids


def _coefficient_parameter_ids(model):
    """``id`` of every parameter a module names in its ``coefficients`` tuple:
    a grid of basis coefficients (a harmonic field's amplitudes), not a linear
    map. Muon must not orthogonalize one - its rows and columns are frequencies,
    not input and output directions - and weight decay must not pull it to
    zero, since its size is the size of the signal it encodes."""
    import torch.nn as nn

    ids = set()
    for m in model.modules():
        for name in getattr(m, "coefficients", ()):
            target = getattr(m, name, None)
            if isinstance(target, nn.Parameter):
                ids.add(id(target))
    return ids


def _coefficient_parameter_names(model):
    """Dotted names of the parameters :func:`_coefficient_parameter_ids`
    finds, for optimizers that exempt weight decay by name."""
    ids = _coefficient_parameter_ids(model)
    return [n for n, p in model.named_parameters() if id(p) in ids]


def _split_muon_params(model):
    """Partition params for Muon: interior >=2D matrices get orthogonalized;
    token-indexing params, norms, biases and scalars go to the secondary (or
    Muon's internal AdamW).

    Muon's library routing is purely ``ndim >= 2``, so without this split it
    would orthogonalize the embedding and output matrices (the classic
    instability). Token-indexing params are found by role
    (:func:`_vocab_parameter_ids`), not by a vocabulary-sized dimension: a byte
    vocabulary of 256 next to a width of 256 made every square matrix look like
    a classifier, and a classifier's parameters include whatever it borrows.

    A matrix that carries ``config.vocab_size`` but declares no role, where that
    size is no width of the model, is probably a missed declaration: it goes to
    the secondary, and is named, so it gets declared.
    """
    vocab_ids = _vocab_parameter_ids(model) | _coefficient_parameter_ids(model)
    config = getattr(model, "config", None)
    vocab = getattr(config, "vocab_size", None)
    widths = {getattr(config, k, None) for k in ("hidden_size", "embed_size")}
    suspect = vocab if isinstance(vocab, int) and vocab not in widths else None

    names = {}
    for n, p in model.named_parameters(remove_duplicate=False):
        names.setdefault(id(p), n)
    muon_params, adamw_params, undeclared = [], [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or id(p) in vocab_ids:
            adamw_params.append(p)
        elif suspect is not None and suspect in p.shape:
            adamw_params.append(p)
            undeclared.append(names.get(id(p), "?"))
        else:
            muon_params.append(p)
    if undeclared:
        print(
            f"[Optimizer] {len(undeclared)} matrix(es) carry vocab_size {suspect} "
            f"but declare no role, so they stay off Muon: {', '.join(undeclared)}. "
            "Name them in their module's `vocab_facing`."
        )
    return muon_params, adamw_params


NEWTON_SCHULZ = ("zero_power_via_newton_schulz_5", "zero_power_via_gram_newton_schulz")


def _newton_schulz_by_device():
    """Run Muon's Newton-Schulz in fp32 off CUDA.

    pytorch_optimizer hardcodes a half-precision dtype, which is a tensor-core
    speedup; CPUs without bf16 matmul units (x86 without AMX, Ampere Altra)
    emulate it, and a 512x768 orthogonalization took 3.6 s in bf16 against 53 ms
    in fp32. The library moves these functions between modules across releases
    and each user imports them by name, so every loaded copy is replaced. On
    CUDA, and whenever the caller passes a ``dtype``, the library's choice
    stands."""
    import sys

    import pytorch_optimizer  # noqa: F401 - loads the modules that hold copies

    wrappers = {}

    def by_device(original):
        def newton_schulz(g, *args, dtype=None, **kwargs):
            if dtype is None and not g.is_cuda:
                dtype = torch.float32
            if dtype is not None:
                kwargs["dtype"] = dtype
            return original(g, *args, **kwargs)

        newton_schulz.by_device = True
        return newton_schulz

    found = False
    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith("pytorch_optimizer"):
            continue
        for name in NEWTON_SCHULZ:
            original = vars(module).get(name)
            if not callable(original):
                continue
            found = True
            if getattr(original, "by_device", False):
                continue
            if id(original) not in wrappers:
                wrappers[id(original)] = by_device(original)
            setattr(module, name, wrappers[id(original)])
    if not found:
        print(
            "[Optimizer] Muon: pytorch_optimizer no longer names its Newton-Schulz "
            f"{NEWTON_SCHULZ[0]}, so it runs in the library's half precision, "
            "which is slow on CPUs without bf16 matmul units."
        )


def _adjusted_lr_flag(rule):
    """The ``use_adjusted_lr`` value that selects ``rule`` in the installed
    pytorch_optimizer: "keller" scales the LR by sqrt(max(1, rows/cols)),
    "moonlight" by 0.2*sqrt(max(rows, cols)). The library swapped which rule
    True means in 4.x, so it is read off ``get_adjusted_lr`` rather than
    assumed: on a 4x1 matrix Keller's rule gives 2 and Moonlight's 0.4."""
    from pytorch_optimizer.optimizer.muon import get_adjusted_lr

    if rule not in ("keller", "moonlight"):
        raise ValueError(f"Muon: adjusted_lr must be keller or moonlight, not {rule!r}")
    true_is_keller = math.isclose(get_adjusted_lr(1.0, (4, 1), True), 2.0)
    return true_is_keller == (rule == "keller")


def _wd_banned_ids(model, ban_list):
    """``id`` of every parameter WD_BAN_LIST exempts from weight decay, matched
    the way ``create_optimizer`` matches it (parameter path or module class)."""
    from pytorch_optimizer import get_optimizer_parameters

    coefficients = _coefficient_parameter_ids(model)
    if not ban_list:
        return coefficients
    _, banned = get_optimizer_parameters(model, 1.0, list(ban_list))
    return {id(p) for p in banned["params"]} | coefficients


def _build_muon(muon_params, adamw_params, profile, banned=frozenset()):
    """Construct Muon across its two incompatible APIs (Praxis tracks bleeding
    edge, so we adapt rather than pin).

    - Old (<=3.5): ``Muon(muon_params, adamw_params=..., betas=...)`` - routes
      by ndim internally, internal-AdamW betas live under ``betas``.
    - New (>=3.10): explicit param groups each flagged ``use_muon``; the
      internal-AdamW betas live under ``adamw_betas``.

    ``adamw_params=None`` builds a Muon-only optimizer (the composite primary).
    ``banned`` (param ids) get their own zero-decay Muon group.
    """
    import inspect

    from pytorch_optimizer import Muon

    _newton_schulz_by_device()
    profile = dict(profile)
    if "adjusted_lr" in profile:
        profile["use_adjusted_lr"] = _adjusted_lr_flag(profile.pop("adjusted_lr"))
    old_api = "adamw_params" in inspect.signature(Muon.__init__).parameters
    if old_api:
        kwargs = dict(profile)
        if "adamw_betas" in kwargs:  # old API names this `betas`
            kwargs["betas"] = kwargs.pop("adamw_betas")
        if adamw_params:
            return Muon(muon_params, adamw_params=adamw_params, **kwargs)
        return Muon(muon_params, **kwargs)

    decayed = [p for p in muon_params if id(p) not in banned]
    exempt = [p for p in muon_params if id(p) in banned]
    groups = [dict(params=decayed, use_muon=True)] if decayed else []
    if exempt:
        groups.append(dict(params=exempt, use_muon=True, weight_decay=0.0))
    if adamw_params:
        groups.append(dict(params=adamw_params, use_muon=False))
    return Muon(groups, **profile)


def _create_muon(model, **profile):
    """Build Muon over interior >=2D matrices, routing embeddings/classifier/norms/
    biases elsewhere.

    With ``secondary_optimizer`` set (e.g. "Lion"), those params get their own
    optimizer via :class:`CompositeOptimizer`; otherwise they use Muon's
    internal AdamW. Weight decay (decoupled) never touches what WD_BAN_LIST
    names; the secondary also leaves its 1D params (norms, biases) undecayed.
    """
    from pytorch_optimizer import Muon

    secondary_name = _secondary_name(profile)
    profile.pop("secondary_optimizer", None)
    secondary_overrides = profile.pop("secondary", None)
    # Optional override for the secondary's weight decay, so a Muon profile can
    # set the decay on the vocab-facing group (embeddings/classifier/crystal centers)
    # independently of the borrowed secondary profile's default.
    secondary_wd = profile.pop("secondary_weight_decay", None)
    banned = _wd_banned_ids(model, profile.get("wd_ban_list"))
    profile = {
        k: v for k, v in profile.items() if k not in ("optimizer_name", "wd_ban_list")
    }
    muon_params, adamw_params = _split_muon_params(model)
    if not muon_params:  # nothing 2D to orthogonalize - Muon would be pointless
        raise ValueError("Muon: no >=2D interior params found to orthogonalize")

    if not secondary_name:
        print(
            f"[Optimizer] Muon: {len(muon_params)} matrices orthogonalized, "
            f"{len(adamw_params)} params (embeddings/classifier/norms/biases) on AdamW."
        )
        return _build_muon(muon_params, adamw_params, profile, banned)

    # Composite: Muon orthogonalizes the body; a separate optimizer drives the
    # vocab-facing params (so Muon gets only the interior group).
    primary = _build_muon(muon_params, None, profile, banned)
    secondary, sec_lr = _build_secondary(
        secondary_name,
        adamw_params,
        wd_override=secondary_wd,
        banned=banned,
        overrides=secondary_overrides,
        coefficients=_coefficient_parameter_ids(model),
    )
    ratio = sec_lr / float(profile["lr"])
    print(
        f"[Optimizer] Muon+{secondary_name}: {len(muon_params)} matrices "
        f"orthogonalized; {len(adamw_params)} vocab-facing params on "
        f"{secondary_name} (lr ratio {ratio:.3g})."
    )
    return CompositeOptimizer(primary, secondary, secondary_lr_ratio=ratio)


def _create_lion_geo(model, **profile):
    """Build LionGeo over the interior >=2D matrices, with the vocab-facing
    params (embeddings/classifier/norms/biases) on a plain secondary via
    :class:`CompositeOptimizer` - the same split as Muon, because the spectral
    branch shares Muon's constraint (never orthogonalize an embedding)."""
    from praxis.optimization.lion_geo import GEOMETRIES, LionGeo

    secondary_name = _secondary_name(profile)
    profile.pop("secondary_optimizer", None)
    secondary_overrides = profile.pop("secondary", None)
    secondary_wd = profile.pop("secondary_weight_decay", None)
    banned = _wd_banned_ids(model, profile.get("wd_ban_list"))
    profile = {
        k: v for k, v in profile.items() if k not in ("optimizer_name", "wd_ban_list")
    }
    geo_params, vocab_params = _split_muon_params(model)
    if not geo_params:  # nothing 2D to blend geometries over
        raise ValueError("LionGeo: no >=2D interior params found")

    primary = LionGeo(geo_params, **profile)
    secondary, sec_lr = _build_secondary(
        secondary_name,
        vocab_params,
        wd_override=secondary_wd,
        banned=banned,
        overrides=secondary_overrides,
        coefficients=_coefficient_parameter_ids(model),
    )
    ratio = sec_lr / float(profile["lr"])
    print(
        f"[Optimizer] LionGeo+{secondary_name}: {len(geo_params)} matrices on the "
        f"{'/'.join(GEOMETRIES)} smear; {len(vocab_params)} vocab-facing params on "
        f"{secondary_name} (lr ratio {ratio:.3g})."
    )
    return CompositeOptimizer(primary, secondary, secondary_lr_ratio=ratio)


def _build_secondary(
    name,
    params,
    wd_override=None,
    banned=frozenset(),
    overrides=None,
    coefficients=frozenset(),
):
    """Build the composite's secondary optimizer over ``params``, with weight
    decay only on its >=2D members that ``banned`` (WD_BAN_LIST's param ids)
    does not exempt - so not on norms, biases or embedding tables.
    ``overrides`` (the primary's ``secondary`` mapping) lay over the borrowed
    profile, and ``wd_override`` (when not None) replaces its weight decay.
    ``coefficients`` (ids of coefficient grids) also run without gradient
    centralization, which would forbid a uniform shift along a grid row.
    Returns ``(optimizer, base_lr)``."""
    from pytorch_optimizer import load_optimizer

    profile, _ = get_optimizer_profile(name, overrides=overrides)
    profile = {
        k: v for k, v in profile.items() if k not in ("optimizer_name", "wd_ban_list")
    }
    wd = profile.pop("weight_decay", 0.0)
    if wd_override is not None:
        wd = wd_override
    base_lr = float(profile.get("lr", 1e-3))

    # Gradient centralization subtracts a gradient's mean over every dim but the
    # first. When the trailing dims are all 1 that mean IS the element, so GC
    # annihilates the gradient to exactly zero and the param is frozen at its
    # init for the entire run - silently, since it still gets optimizer state
    # and a step count. Such params get their own group with GC off rather than
    # a warning, because there is no configuration in which zeroing them is
    # what was wanted. (Cost us the learnable per-depth RoPE theta, which is
    # nn.Embedding-shaped [depth, 1]; see praxis/encoding/rope.py.)
    def _gc_degenerate(p):
        return p.ndim > 1 and all(s == 1 for s in p.shape[1:])

    frozen_by_gc = (
        [p for p in params if _gc_degenerate(p) or id(p) in coefficients]
        if profile.get("use_gc")
        else []
    )
    # Identity, not ``in``: tensor __eq__ is elementwise and would raise here.
    gc_ids = {id(p) for p in frozen_by_gc}
    rest = [p for p in params if id(p) not in gc_ids]
    decayed = lambda p: p.ndim >= 2 and id(p) not in banned  # noqa: E731
    groups = [
        {"params": [p for p in rest if decayed(p)], "weight_decay": wd},
        {"params": [p for p in rest if not decayed(p)], "weight_decay": 0.0},
    ]
    degenerate = [p for p in frozen_by_gc if id(p) not in coefficients]
    if frozen_by_gc:
        for decay in (True, False):
            group = [p for p in frozen_by_gc if decayed(p) == decay]
            if group:
                groups.append(
                    {
                        "params": group,
                        "weight_decay": wd if decay else 0.0,
                        "use_gc": False,
                    }
                )
    if degenerate:
        print(
            f"[Optimizer] {len(degenerate)} param(s) with GC-degenerate shapes "
            f"({', '.join(sorted({str(tuple(p.shape)) for p in degenerate}))}) "
            "moved to a use_gc=False group; GC would zero their gradients."
        )
    return load_optimizer(name.lower())(groups, **profile), base_lr


def get_optimizer(model, wrappers=(), *args, **kwargs):
    """Build the base optimizer and apply a sequence of registry wrappers.

    ``wrappers`` is an ordered list of ``wrappers`` keys (e.g.
    ``["ortho", "schedule_free"]``), applied innermost-first. Schedule-free
    wrappers handle their own lr/weight-decay prep, so nothing here is
    special-cased.
    """
    base_name = str(kwargs.get("optimizer_name", "")).lower()
    if base_name == "muon":
        optimizer = _create_muon(model, **kwargs)
    elif base_name == "liongeo":
        optimizer = _create_lion_geo(model, **kwargs)
    else:
        if kwargs.get("wd_ban_list") is not None:
            kwargs["wd_ban_list"] = list(kwargs["wd_ban_list"]) + (
                _coefficient_parameter_names(model)
            )
        optimizer = create_optimizer(model, *args, **kwargs)
    _promote_tasker_lr(optimizer, model)
    install_cautious(optimizer)
    optimizer = SequentialWrapper(wrappers)(optimizer)
    if hasattr(optimizer, "train"):
        optimizer.train()
    return optimizer


def safe_parameter_stats(model, optimizer=None):
    """Compute parameter statistics, returning {} if anything goes wrong."""
    try:
        if optimizer is not None:
            return get_parameter_stats(model, optimizer)
        return get_parameter_stats(model)
    except Exception:
        return {}


def build_optimizer_and_scheduler(
    model,
    cfg,
    optimizer_config,
    disable_schedule,
    warmup_steps,
    services=None,
    param_stats=None,
):
    """Create the optimizer and scheduler, refreshing param stats.

    Returns ``(optimizer, scheduler, param_stats)``. On a stats failure the
    passed-in ``param_stats`` is kept so the API server isn't cleared.
    """
    from praxis.schedulers import get_scheduler_func

    # Let a multi-stage model re-warm the LR when a later stage activates cold
    # params (e.g. CALM's trunk/classifier at the codec freeze). Reads the boundary
    # live each step; -1 until/unless one is reported.
    stage_anchor = getattr(model, "stage_warmup_anchor", None)
    scheduler_func = get_scheduler_func(
        optimizer_config=optimizer_config,
        disable_schedule=disable_schedule,
        warmup_steps=warmup_steps,
        stage_anchor=stage_anchor,
    )

    def make_optimizer(module):
        return get_optimizer(
            module, wrappers=cfg.optimizer_wrappers, **optimizer_config
        )

    if hasattr(model, "layer_projections"):
        # Mono-Forward: every layer steps its own optimizer and schedule.
        from praxis.trainers.mono_forward.optimizer import build_layerwise

        optimizer, scheduler = build_layerwise(model, make_optimizer, scheduler_func)
    else:
        optimizer = make_optimizer(model)
        scheduler = scheduler_func(optimizer)

    api_server = getattr(services, "api_server", None)
    try:
        param_stats = get_parameter_stats(model, optimizer)
        if api_server and hasattr(api_server, "update_param_stats"):
            api_server.update_param_stats(param_stats)
    except Exception:
        pass

    return optimizer, scheduler, param_stats


registry.declare(
    "optimizers",
    title="Optimizer profiles",
    doc=(
        (
            "Named optimizer presets built on pytorch-optimizer (settings reference: "
            "https://pytorch-optimizers.readthedocs.io/en/latest/optimizer). Each entry "
            "carries its concrete settings (lr, betas, weight decay, ...). Names are "
            "case-insensitive."
        )
    ),
    entries={
        "AdamW": Entry(
            dict(
                optimizer_name="AdamW",
                lr=1e-3,
                weight_decay=0.1,
                betas=(0.9, 0.95),
            ),
            "AdamW with decoupled weight decay: the conventional baseline.",
        ),
        "Lion": Entry(
            dict(
                optimizer_name="Lion",
                lr=0.0003,
                weight_decay=0.1,
                betas=(0.95, 0.98),
                use_gc=True,
                adanorm=True,
                cautious=True,
            ),
            (
                "Lion, a sign update on interpolated momentum, with gradient "
                "centralization, AdaNorm and cautious masking. The default optimizer."
            ),
        ),
        "MARS": Entry(
            dict(
                optimizer_name="MARS",
                mars_type="shampoo",
                lr=0.0003,
                gamma=0.025,
                optimize_1d=True,
                betas=(0.95, 0.99),
                betas_1d=(0.9, 0.95),
                weight_decay=0.1,
                weight_decay_1d=0.1,
                cautious=True,
            ),
            (
                "MARS variance-reduced momentum in its Shampoo-preconditioned form, "
                "with cautious masking. 1-D params are optimized by MARS too "
                "(``optimize_1d``), under their own betas and weight decay."
            ),
        ),
        "Muon": Entry(
            dict(
                optimizer_name="Muon",
                lr=0.01,
                momentum=0.95,
                nesterov=True,
                weight_decay=0.1,
                adjusted_lr="keller",
                # None puts the vocab-facing params on Muon's internal AdamW instead;
                # the adamw_* keys below apply only in that case.
                secondary_optimizer="Lion",
                adamw_lr=0.0003,
                adamw_betas=(0.9, 0.95),
                adamw_wd=0.0,
            ),
            (
                "Muon over the interior >=2D matrices: each momentum update is "
                "orthogonalized by Newton-Schulz, a bounded step, and "
                "``adjusted_lr`` scales the LR by sqrt(max(1, rows/cols)) (Keller "
                'Jordan\'s rule, the scale lr 0.01-0.02 is set for; "moonlight" picks '
                "0.2*sqrt(max dim), which wants an AdamW-sized lr), "
                "which is automatic and robust to variable latent shapes. Embeddings, the "
                "classifier, norms and biases never reach Muon, since orthogonalizing "
                "an embedding matrix is the classic instability; they go to a Lion "
                "secondary through CompositeOptimizer, whose sign signal suits "
                "token-frequency geometry beside Muon's full-spectrum signal in the "
                "interior. The lr is conservative for small-model LM; warmup ramps it "
                "in."
            ),
        ),
        "MuonGeo": Entry(
            dict(
                optimizer_name="Muon",
                lr=0.01,
                momentum=0.95,
                nesterov=True,
                weight_decay=0.0,
                adjusted_lr="keller",
                secondary_optimizer="Lion",
                secondary_weight_decay=0.0,
                adamw_lr=0.0003,
                adamw_betas=(0.9, 0.95),
                adamw_wd=0.0,
            ),
            (
                "Muon with weight decay at zero, on both the orthogonalized matrices "
                "and the Lion secondary's vocab-facing params. Weight decay is one "
                "global complexity dial, and this architecture already controls bias "
                "and variance with targeted mechanisms (a smoothness prior, a delta "
                "regularizer), so a uniform shrink erodes the persistent geometry "
                "(corpus rhythm, crystal centers) that a small model's signal lives "
                "in. Norm control is structural: Muon bounds the step, harmonic "
                "latents are RMS-normalized and harmonic bases are fixed buffers. "
                "Watch the weight-norm cards: if the geometry-bearing matrices grow "
                "unbounded, restore a light decay."
            ),
        ),
        "LionGeo": Entry(
            dict(
                optimizer_name="LionGeo",
                lr=0.0003,
                betas=(0.95, 0.98),
                weight_decay=0.0,
                secondary_optimizer="Lion",
                secondary_weight_decay=0.0,
            ),
            (
                "Lion's machinery under three geometries. sign(), Newton-Schulz and "
                "RMS-rescaled momentum are steepest descent under the "
                "elementwise-infinity, spectral and Frobenius norms; LionGeo computes "
                "all three normalizations of one shared Lion momentum and blends them "
                "per matrix with a SMEAR-style softmax whose logits adapt online by "
                "hypergradient descent, floored so no geometry is extinguished. Every "
                "branch is RMS-matched to 1, so one Lion-scale lr bounds the step "
                "wherever the blend settles. Weight decay is zero, as in MuonGeo; "
                "embeddings, the classifier, norms and biases go to a plain Lion "
                "secondary. Read opt_geo_share and opt_geo_share_spread."
            ),
        ),
        "Prodigy": Entry(
            dict(
                optimizer_name="Prodigy",
                lr=1.0,
                weight_decay=0.1,
                betas=(0.9, 0.95),
                beta3=0.98,
                growth_rate=float("inf"),
                d_coef=0.1,
                bias_correction=True,
                safeguard_warmup=False,
                disable_schedule=True,
            ),
            (
                "Prodigy: estimates its own step size online (lr is a multiplier on "
                "the estimate, left at 1.0), so it runs without an LR schedule."
            ),
        ),
    },
)

WD_BAN_LIST = [
    "bias",
    "edge_embeddings",
    "spatial_embeddings",
    "Embedding",
    "BatchNorm",
    "BatchNorm1d",
    "BatchNorm2d",
    "BatchNorm3d",
    "GroupNorm",
    "LayerNorm",
    "RMSNorm",
    "InstanceNorm",
    "InstanceNorm1d",
    "InstanceNorm3d",
    "InstanceNorm2d",
    "PReLU",
    "SinLU",
    "NMDA",
    "Serpent",
    "Servant",
]
