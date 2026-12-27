"""Inline edits: single-value substitutions the paper splices into its prose.

Where a :mod:`~praxis.pillars.framing` fragment injects a whole section, an
inline edit replaces one token - a count, a rate, a metric - with a value
computed from the repository. Each edit is one ``.md`` document in ``inlines/``
(:mod:`~praxis.pillars.prose`); the value comes from a named *provider*
registered here in code.

An inline document::

    ---
    macro: paperTrunkSwap       # the \\paperTrunkSwap command in main.tex
    provider: trunk_swap        # a @provider function below
    args: {}                    # optional kwargs passed to the provider
    fallback: ""                # macro body when the provider yields None
    ---

    Decoding a row on another row's trunk output costs \\(\\approx
    {value:.3f}\\) bits per token on the current run.

The prose after the front matter is the sentence the value lands in, in LaTeX.
``{value}`` marks where it goes and takes a format spec (``{value:.3f}``);
every other brace is LaTeX's. A sentence follows the paragraph it is spliced
into, so it is emitted with one space before it. A document with no prose
renders the bare value, with no space.

Resolution: the provider is called with ``args``; if it returns ``None`` the
edit is *absent* and the paper's ``\\providecommand`` fallback stands, so a
metric that does not exist for a given run simply leaves the prose unchanged.
Otherwise the rendered value is emitted as a ``\\newcommand`` that overrides
the fallback.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from praxis.pillars.prose import paragraphs, read_document

# Inline-edit definitions live in this package's own directory, beside this file.
INLINES_DIR = Path(__file__).parent
# This file is now praxis/pillars/inlines/__init__.py, so repo root is parents[3].
REPO_ROOT = Path(__file__).parents[3]
OUT_PATH = REPO_ROOT / "research" / "inlines.tex"

PROVIDERS: Dict[str, Callable[..., Optional[Any]]] = {}
# Where a value lands in an inline's sentence: {value}, or {value:.3f}.
_VALUE = re.compile(r"\{value(?::([^{}]*))?\}")


def provider(name: str):
    """Register a value provider. A provider returns a value, or ``None`` to
    signal "no value for this run" (the paper keeps its fallback)."""

    def wrap(fn):
        PROVIDERS[name] = fn
        return fn

    return wrap


@provider("run_count")
def _run_count() -> Optional[int]:
    """Number of recorded runs (run dirs carrying a config.json). Always
    defined while any run exists; ``None`` only on an empty checkout."""
    n = len(glob.glob(str(REPO_ROOT / "build" / "runs" / "*" / "config.json")))
    return n or None


@provider("recurrent_steps")
def _recurrent_steps() -> Optional[int]:
    """How many times the current run revisits its layers (depth // num_layers),
    or ``None`` when the run is not recurrent - so the prose only states a count
    when there is one."""
    from praxis.pillars.framing import newest_experiment, resolve_config

    experiment = newest_experiment()
    if not experiment:
        return None
    return resolve_config(experiment).get("recurrent_steps")


@provider("solve_tolerance")
def _solve_tolerance() -> Optional[str]:
    """Where the current run's equilibrium solve stops, as the words after
    "falls": ``None`` (the fallback, one percent) for the plain profile."""
    from praxis import registry
    from praxis.halting import solves
    from praxis.halting.equilibrium import TOLERANCE
    from praxis.pillars.framing import newest_experiment, resolve_config

    experiment = newest_experiment()
    if not experiment:
        return None
    key = resolve_config(experiment).get("halting_type")
    if not solves(type("Config", (), {"halting_type": key})()):
        return None
    options = getattr(registry.lookup("halting", key), "keywords", {})
    finest = options.get("finest", TOLERANCE)
    patience = options.get("patience", 1)
    if finest >= TOLERANCE and patience == 1:
        return None
    words = {2: "two", 3: "three", 4: "four"}
    if finest < TOLERANCE:
        phrase = (
            "under a tolerance that tightens at every turn, eased from "
            f"\\({TOLERANCE:g}\\) at the first refinement to \\({finest:g}\\) at "
            "the last"
        )
    else:
        phrase = "under one percent"
    if patience > 1:
        phrase += "," if finest < TOLERANCE else ""
        phrase += (
            f" for {words.get(patience, patience)} turns in a row, so a single dip "
            "under it does not end the solve"
        )
    return phrase


@provider("physical_layers")
def _physical_layers() -> Optional[int]:
    """How many distinct physical layers the current run stacks (``num_layers``),
    as opposed to the ``depth`` it unrolls them to. The recurrent prose needs
    both numbers - N layers turned over K steps - and hardcoding either one bakes
    a single run's shape into every build. ``None`` when the run is not
    recurrent, which is also when that prose is gated off."""
    from praxis.pillars.framing import newest_experiment, resolve_config

    experiment = newest_experiment()
    if not experiment:
        return None
    config = resolve_config(experiment)
    return config.get("num_layers") if config.get("recurrent") else None


@provider("arc_turning")
def _arc_turning() -> Optional[str]:
    """The clause naming which Arc modules make the recurrent turn explicit.

    Two independent switches: ``attention_type`` starting with ``arc``
    (ArcAttention, which warps the rotary phase per depth) and ``ffn_type ==
    "arc"`` (ArcGLU, which warps the gate). The recurrent-watch prose used to
    assert both unconditionally, which is false in both directions - the
    abstractinator family runs arc attention with a PEER feedforward, and
    several recurrent runs (delta, mike, theta, wavelet) use neither. Returns
    ``None`` when neither is configured, so the sentence drops out entirely
    rather than naming a module the run did not build.

    Prose lives here rather than in the document because subject and verb agreement
    differ per case; the invariant tail stays in the inline's format string.
    (Same shape as ``head_name``, which also returns a rendered noun phrase.)"""
    from praxis.pillars.framing import newest_experiment, resolve_config

    experiment = newest_experiment()
    if not experiment:
        return None
    config = resolve_config(experiment)
    depth_signal = r"a \texttt{current\_depth} signal"
    has_attn = str(config.get("attention_type", "")).startswith("arc")
    has_glu = config.get("ffn_type") == "arc"
    if has_attn and has_glu:
        return (
            "ArcAttention and ArcGLU make the turning explicit: each carries "
            f"{depth_signal} and warps its rotary phase and its gate per step"
        )
    if has_attn:
        return (
            "ArcAttention makes the turning explicit: it carries "
            f"{depth_signal} and warps its rotary phase per step"
        )
    if has_glu:
        return (
            "ArcGLU makes the turning explicit: it carries "
            f"{depth_signal} and warps its gate per step"
        )
    return None


@provider("license_epoch")
def _license_epoch() -> Optional[str]:
    """The LICENSE copyright stamp: a fractional year rewritten at every launch
    (see ``update_license_timestamp``), so the repo - which the model trains
    on - carries the instant of its own last observation. The paper cites the
    live value so the prose and the artifact can never drift apart."""
    try:
        line = (REPO_ROOT / "LICENSE").read_text().splitlines()[2]
    except (OSError, IndexError):
        return None
    match = re.search(r"Copyright \(c\) ([0-9]{4}\.[0-9]+)", line)
    return match.group(1) if match else None


# Display names for ``classifiers`` keys whose prose noun isn't just the key.
_CLASSIFIER_DISPLAY = {
    "prismatic3": "three-arm prismatic",
    "harmonic_conditional": "harmonic",
    "crystal_harmonic": "harmonic-crystal",
    "crystal_harmonic_static": "harmonic-crystal",
}


@provider("head_name")
def _head_name() -> Optional[str]:
    """The current run's classifier as a prose noun phrase ("harmonic head",
    "prismatic head", ...), derived from its resolved config rather than
    hardcoded into the body. ``None`` when no run exists. The phrase keeps the
    paper's own noun (``\\paperHeadName``)."""
    from praxis.pillars.framing import newest_experiment, resolve_config

    experiment = newest_experiment()
    if not experiment:
        return None
    classifier = str(resolve_config(experiment).get("classifier_type", "")).strip()
    if not classifier:
        return None
    return _CLASSIFIER_DISPLAY.get(classifier, classifier.replace("_", " ")) + " head"


def _latest_metric(metric_name: str) -> Optional[float]:
    """Latest value of ``metric_name`` for the current run, or ``None`` when no
    run exists or the run never logged it (so the paper only reports a measured
    value when one was produced)."""
    from praxis.pillars.framing import newest_experiment
    from praxis.pillars.runs import discover_runs, experiment_stems, metric_series

    experiment = newest_experiment()
    if not experiment:
        return None
    run = next(
        (r for r in discover_runs(experiment_stems()) if r["name"] == experiment),
        None,
    )
    if not run:
        return None
    series = metric_series(run, metric_name, min_points=1)
    return series[-1][1] if series else None


@provider("harmonic_concentration")
def _harmonic_concentration() -> Optional[float]:
    """Latest Hoyer sparsity of the harmonic amplitude grid for the current run
    (a harmonic classifier only)."""
    return _latest_metric("harmonic_concentration")


@provider("field_instance")
def _field_instance() -> Optional[str]:
    """Where this run's harmonic field is, as a sentence for the section that
    describes one. The registry answers it (praxis/classifiers, ``classifier_traits``),
    because the prismatic family is not the same question: prismatic10 has arms
    and no stem, and the bare crystal classifier has none either."""
    from praxis.pillars.framing import newest_experiment, resolve_config

    experiment = newest_experiment()
    if not experiment:
        return None
    config = resolve_config(experiment)
    carrier = config.get("field_carrier")
    if carrier == "classifier":
        name = _head_name() or "harmonic head"
        return f" The current run builds that field in its {name}."
    if carrier == "encoder":
        return (
            " The current run builds no such field in its classifier. Its harmonic "
            "latent is the one below: patch latents rotated into the standing-wave "
            "basis, their amplitudes quantized - so the field readings in this "
            "section are read off the runs whose classifier carried one."
        )
    if carrier == "none":
        return (
            " The current run builds neither, so this section describes the "
            "mechanism rather than the run."
        )
    return None


@provider("delta_instance")
def _delta_instance() -> Optional[str]:
    """Whether this run's field carries the input-conditional delta the
    variance paragraph defines. A plain ``harmonic`` head builds a static field
    only; without this sentence the paper would describe a variance axis the
    run does not have. Empty when the run builds no field at all
    (``field_instance`` already says so)."""
    from praxis.classifiers import classifier_traits
    from praxis.pillars.framing import newest_experiment, resolve_config

    experiment = newest_experiment()
    if not experiment:
        return None
    classifier = str(resolve_config(experiment).get("classifier_type", "")).strip()
    if not classifier:
        return None
    traits = classifier_traits(classifier)
    if not traits["harmonic_field"]:
        return ""
    if traits["conditional_delta"]:
        return " The current run builds this delta, and reports its delta norm."
    return (
        " The current run's field is static: it builds no delta, so its variance "
        "axis is empty by construction and its delta norm reads zero. It measures "
        "the bias axis alone."
    )


# Rotary profiles on the fixed geometric lattice, and those that learn their
# frequencies or warp their phase (praxis/encoding).
_LATTICE_ROTARY = {
    "rope": "rotary position encoding",
    "hope": "high-frequency rotary encoding",
}
_LEARNED_ROTARY = {"rope_learned_rates": "learned rates", "arc": "a learned phase warp"}
# Activation profiles that oscillate in their input (praxis/activations).
_PERIODIC_ACTIVATIONS = {
    "serpent": "Serpent",
    "servant": "Servant",
    "snake": "Snake",
    "sin": "a sine",
    "sin_cos": "a sine-cosine pair",
    "sinlu": "SinLU",
    "jagged_sin": "a jagged sine",
    "periodic_relu": "a periodic ReLU",
}


@provider("harmonic_carriers")
def _harmonic_carriers() -> Optional[str]:
    """Which parts of the current run are harmonic in the Definitions' strict
    sense, and which are only periodic, as sentences for the paragraph that
    follows the definitions. Rotary encoding has the fixed lattice and a frozen
    positional clock, but each query and key brings its own phase to a band;
    a periodic activation learns its frequencies. Neither makes the
    representation harmonic, and the paper says so rather than letting
    "harmonic" stand for "oscillating"."""
    from praxis.pillars.framing import newest_experiment, resolve_config

    experiment = newest_experiment()
    if not experiment:
        return None
    config = resolve_config(experiment)
    sentences = []
    if config.get("has_harmonic_field"):
        sentences.append(
            "This run builds the harmonic head's field, the instance "
            "Section~\\ref{sec:manifold} measures."
        )
    encoder = str(config.get("encoder_type", ""))
    if encoder.startswith("calm") or config.get("uses_harmonic_bottleneck"):
        sentences.append(
            "Its encoder carries a harmonic latent (Section~\\ref{sec:harmonic})."
        )
    if not config.get("harmonic_representation"):
        sentences.append(
            "This run builds neither the harmonic head's field nor a harmonic codec. "
            "Where the text speaks of the field, its frozen phases or its "
            "diagnostics, it describes the mechanism the framework provides, not "
            "this run, and no number reported for this run measures them."
        )
    encoding = str(config.get("encoding_type", ""))
    if encoding in _LATTICE_ROTARY:
        sentences.append(
            f"Its attention uses {_LATTICE_ROTARY[encoding]}~\\cite{{su2024roformer}}, "
            "which meets half of the definition: a fixed geometric lattice of "
            "frequencies, turned by position on a clock nobody trains. The other "
            "half fails, because the phase each query and key brings to a band is "
            "set by its content; rotary encoding carries position harmonically "
            "without making the representation harmonic."
        )
    elif encoding in _LEARNED_ROTARY:
        sentences.append(
            f"Its rotary position encoding, with {_LEARNED_ROTARY[encoding]}, is "
            "periodic on no fixed lattice, so it is not harmonic in this sense."
        )
    # One named nonlinearity only: a mixture is not "its nonlinearity, X".
    names = config.get("activations") or []
    activation = names[0] if len(names) == 1 else None
    if activation in _PERIODIC_ACTIVATIONS:
        where = (
            " (Section~\\ref{sec:harmonic} describes it)"
            if activation == "serpent"
            else ""
        )
        sentences.append(
            f"Its feedforward nonlinearity, {_PERIODIC_ACTIVATIONS[activation]}, "
            "oscillates, but learns its frequencies per feature: periodic, not "
            f"harmonic in the sense above{where}."
        )
    return " " + " ".join(sentences) if sentences else None


@provider("copy_gain")
def _copy_gain() -> Optional[float]:
    """Latest in-context copy gain for the current run - bits per token saved on
    a repeated passage. The measured form of what a frozen attention geometry is
    predicted not to do; ``None`` (paragraph unchanged) before a validation pass
    has run."""
    return _latest_metric("val_copy_gain")


@provider("trunk_swap")
def _trunk_swap() -> Optional[float]:
    """Latest trunk swap cost for the current run - bits per token lost when a
    row is decoded on another row's trunk output. The measured form of the
    bottleneck's second pole; ``None`` for a run with no separable trunk."""
    return _latest_metric("val_trunk_swap")


@provider("depth_tilt_slope")
def _depth_tilt_slope() -> Optional[float]:
    """Latest change in the tip-over-head deviation ratio from the first depth
    step to the last. The density conjecture's own instrument; ``None`` for a run
    that logs no depth trajectory."""
    return _latest_metric("depth/tilt_slope")


@provider("equilibrium_reading")
def _equilibrium_reading() -> Optional[str]:
    """The equilibrium loop's neighbor readings for the current run, as one
    sentence: token-to-token distance of the fixed points against random pairs
    and the loop's input, and turns to settle from the previous token's answer
    against a random token's. Inference readings where logged, else training;
    the warm-start probe runs in training only. ``None`` (the paragraph ends
    on its prediction) for a run that logs none of them."""

    def latest(key: str) -> Optional[float]:
        value = _latest_metric(f"halting/eval_{key}")
        return value if value is not None else _latest_metric(f"halting/train_{key}")

    neighbor, pair = latest("time_residual"), latest("pair_residual")
    if neighbor is None or pair is None:
        return None
    sentence = (
        " On the current run, neighboring fixed points sit "
        f"\\(\\approx {neighbor:.2f}\\) apart in relative distance, against "
        f"\\(\\approx {pair:.2f}\\) for random pairs"
    )
    source = latest("input_time_residual")
    if source is not None:
        sentence += (
            f" and \\(\\approx {source:.2f}\\) for neighbors in the loop's input"
        )
    sentence += "."
    warm = _latest_metric("halting/train_warm_position_loops")
    random = _latest_metric("halting/train_random_position_loops")
    gap = _latest_metric("halting/train_start_gap")
    tolerance = latest("tolerance")
    if tolerance is None:
        tolerance = 0.01
    if warm is not None and random is not None:
        sentence += (
            " Started from the previous token's answer a position settles in "
            f"\\(\\approx {warm:.1f}\\) turns, from a random token's in "
            f"\\(\\approx {random:.1f}\\)"
        )
        if gap is not None:
            sentence += (
                f", and the warm and cold solves end \\(\\approx {gap:.3f}\\) "
                f"apart against an exit tolerance of {tolerance:.2g}"
            )
        sentence += "."
    return sentence


@provider("source_mixing_reading")
def _source_mixing_reading() -> Optional[str]:
    """The loop-history mix's readings for the current run, as one sentence: bits
    lost when every earlier loop's source is replaced by the current one, and how
    far the answer moves when the solve runs ten times tighter. ``None`` (the
    paragraph ends on its readings' definitions) for a run that logs neither."""
    swap = _latest_metric("val_source_swap")
    tight = _latest_metric("halting/train_tight_gap")
    if swap is None and tight is None:
        return None
    parts = []
    if swap is not None:
        parts.append(
            "replacing the earlier loops' states with the current one costs "
            f"\\(\\approx {swap:.3f}\\) bits per token"
        )
    if tight is not None:
        parts.append(
            "solving ten times tighter moves the answer by "
            f"\\(\\approx {tight:.3f}\\) in relative distance"
        )
    return " On the current run, " + ", and ".join(parts) + "."


@provider("loop_history_reading")
def _loop_history_reading() -> Optional[str]:
    """The loop-history activation's readings for the current run, as one
    sentence: the mean absolute per-unit weight with the share of units pushing,
    and bits lost when no unit reads its previous loop. ``None`` (the paragraph
    ends on its readings' definitions) for a run that logs neither."""
    size = _latest_metric("loop_history_alpha_abs")
    pushing = _latest_metric("loop_history_pushing")
    swap = _latest_metric("val_history_swap")
    if size is None and swap is None:
        return None
    parts = []
    if size is not None:
        part = f"the mean \\(|\\alpha|\\) is \\(\\approx {size:.3f}\\)"
        if pushing is not None:
            part += f" with {100 * pushing:.0f}\\% of units pushing"
        parts.append(part)
    if swap is not None:
        parts.append(
            "denying every unit its previous turn costs "
            f"\\(\\approx {swap:.3f}\\) bits per token"
        )
    return " On the current run, " + ", and ".join(parts) + "."


@provider("density_profile")
def _density_profile() -> Optional[str]:
    """The equilibrium solve's tip-over-head tilt at the first refinement and at
    exit for the current run, as a sentence: the density falsifier read on a
    loop that settles. Inference readings where logged, else training. ``None``
    for a run with no such solve."""

    def latest(key: str) -> Optional[float]:
        value = _latest_metric(f"halting/eval_{key}")
        return value if value is not None else _latest_metric(f"halting/train_{key}")

    first, last = latest("tilt_first"), latest("tilt_exit")
    if first is None or last is None:
        return None
    return (
        " On the current run, the tip still moves \\(\\approx 10^{"
        f"{first:+.1f}"
        "}\\) times as far as the head at the solve's first refinement and "
        "\\(\\approx 10^{"
        f"{last:+.1f}"
        "}\\) times at its exit, relative to each position's norm."
    )


@provider("mtp_accept_run")
def _mtp_accept_run() -> Optional[float]:
    """Latest accepted-run EMA for the current run's speculative decode - the
    measured extrapolation horizon, in bytes committed per verify. Only logged
    once generation has run, so ``None`` (paragraph unchanged) before then."""
    return _latest_metric("mtp_accept_run")


@provider("mtp_field_concentration")
def _mtp_field_concentration() -> Optional[float]:
    """Latest Hoyer sparsity of the MTP bank's Serpent frequency spectrum - the
    light-transform analogue of the harmonic field's concentration. Logged by
    every harmonic bank (vear, serpent_rnn, per_depth); ``None`` (paragraph
    unchanged) for a run whose MTP is something else, or has none."""
    return _latest_metric("mtp_field_concentration")


@dataclass(frozen=True)
class InlineEdit:
    """One macro substitution, loaded from an inlines/*.md document."""

    id: str
    macro: str
    provider: str
    fallback: str
    sentence: str = ""
    args: Dict[str, Any] = field(default_factory=dict)

    def resolve(self) -> Optional[str]:
        """Rendered macro body, or ``None`` if the provider yields no value."""
        fn = PROVIDERS.get(self.provider)
        if fn is None:
            raise KeyError(f"{self.id}: unknown provider '{self.provider}'")
        value = fn(**self.args)
        if value is None:
            return None
        if not self.sentence:
            return str(value)
        return " " + _VALUE.sub(
            lambda spec: format(value, spec.group(1) or ""), self.sentence
        )


def _load_inline(path: Path) -> InlineEdit:
    raw, prose = read_document(path)
    for key in ("macro", "provider", "fallback"):
        if key not in raw:
            raise ValueError(f"{path.name}: inline must define '{key}'")
    return InlineEdit(
        id=path.stem,
        macro=raw["macro"],
        provider=raw["provider"],
        fallback=raw["fallback"],
        sentence=paragraphs(prose),
        args=raw.get("args") or {},
    )


def load_inlines() -> Dict[str, InlineEdit]:
    """All inline edits from ``inlines/``, keyed by id (filename stem)."""
    return {p.stem: _load_inline(p) for p in sorted(INLINES_DIR.glob("*.md"))}


INLINES: Dict[str, InlineEdit] = load_inlines()


def export_inlines() -> Dict:
    """Resolve every inline edit and write research/inlines.tex - one
    ``\\newcommand`` per edit that yields a value; edits whose provider returns
    ``None`` are omitted so the paper's ``\\providecommand`` fallback stands.
    Returns a summary dict."""
    lines = ["% Generated by praxis/pillars/inlines - do not edit by hand."]
    resolved, absent = {}, []
    for edit_id, edit in INLINES.items():
        body = edit.resolve()
        if body is None:
            absent.append(edit_id)
            continue
        resolved[edit_id] = body
        lines.append(f"\\newcommand{{\\{edit.macro}}}{{{body}}}")
    OUT_PATH.write_text("\n".join(lines) + "\n")
    return {"resolved": resolved, "absent": absent}
