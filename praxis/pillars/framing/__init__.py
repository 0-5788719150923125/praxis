"""Loader for the paper's conditionally-rendered sections.

Each fragment is one document in this package's ``framing/`` directory (data
only - id is the filename stem; format in :mod:`praxis.pillars.prose`); all
logic lives here. A fragment declares a ``requires`` predicate over
the resolved experiment config and carries one self-contained chunk of LaTeX
(typically a ``\\subsection``), so the paper never claims geometry it didn't
build.

A fragment file::

    ---
    section: harmonic           # paper anchor it slots into
    order: 20                   # sort within the section
    requires:                   # AND across keys, OR (fnmatch) within a key
      classifier_type: [crystal, prismatic]
    ---

    \\subsection{...}

    The prose wraps across as many
    lines as you like; a blank line starts a new paragraph.

Matching: a fragment is active when, for every key in ``requires``, the run's
value matches at least one accepted value (``fnmatch`` patterns allowed, e.g.
``calm*``). An empty/absent ``requires`` always renders. The export tool groups
active fragments by ``section`` and concatenates each group's bodies (in
``order``) into one ``\\paperFraming<Section>`` macro that ``body.tex`` drops in.

Threads: the paper being built is one more gate key, ``thread`` (the
``--title`` layout, :mod:`praxis.pillars.thread`). Prose that argues one
paper's thesis names it (``thread: blind_watchmaking``), so another thread
built on the same ``body.tex`` hooks does not inherit it. A fragment that only
describes a mechanism gates on the config alone and is shared.

Switches: a phrase or a figure detail that turns on one gate key is not worth
a fragment, so each key in ``SWITCHES`` is also emitted as a TeX conditional
(``\\ifpaperGhostmax``, ``\\ifpaperHarmonic``) that ``body.tex`` and the
fragments branch on in place. ``main.tex`` declares each one false, so a clean
checkout claims nothing it didn't build.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from praxis.cli.loaders.experiments import load_rendered_config
from praxis.pillars.prose import paragraphs, read_document
from praxis.pillars.proofs import PROOFS, render_proof
from praxis.pillars.runs import experiment_name, experiment_stems
from praxis.pillars.thread import DEFAULT_THREAD
from praxis.migrations import rename_legacy_config

# Fragment definitions live in this package's own directory, beside this file.
FRAMING_DIR = Path(__file__).parent
# This file is now praxis/pillars/framing/__init__.py, so repo root is parents[3].
REPO_ROOT = Path(__file__).parents[3]
RUNS_DIR = REPO_ROOT / "build" / "runs"
EXP_DIR = REPO_ROOT / "experiments"
OUT_PATH = REPO_ROOT / "research" / "framing.tex"

# Gate key -> TeX conditional name (declared with \newif in main.tex).
SWITCHES: Dict[str, str] = {
    "uses_ghostmax": "paperGhostmax",
    "uses_dropoff": "paperDropoff",
    "harmonic_representation": "paperHarmonic",
}


@dataclass(frozen=True)
class Fragment:
    """One gated chunk of paper prose, loaded from a framing/*.md file."""

    id: str
    section: str
    body: str
    requires: Dict[str, List[str]] = field(default_factory=dict)
    order: int = 100
    proofs: List[str] = field(default_factory=list)

    def matches(self, config: Dict) -> bool:
        """True if every required key in ``config`` hits an accepted value."""
        for key, accepted in self.requires.items():
            value = config.get(key)
            if value is None:
                return False
            # A list-valued key (e.g. ``activations``) matches on any element.
            values = value if isinstance(value, (list, tuple)) else [value]
            if not any(_match_one(v, pat) for v in values for pat in accepted):
                return False
        return True


# Comparison prefixes for numeric gating (e.g. requires: {recurrent_steps: [">1"]}).
# Longest operators first so ">=" is not read as ">".
_CMP = [
    (">=", lambda a, b: a >= b),
    ("<=", lambda a, b: a <= b),
    ("==", lambda a, b: a == b),
    (">", lambda a, b: a > b),
    ("<", lambda a, b: a < b),
]


def _match_one(value, pat) -> bool:
    """A config value matches a pattern by numeric comparison (``>1``, ``<=4``)
    when the pattern carries an operator, else by ``fnmatch`` on its string."""
    pat = str(pat)
    for op_str, op in _CMP:
        if pat.startswith(op_str):
            try:
                return op(float(value), float(pat[len(op_str) :]))
            except (TypeError, ValueError):
                return False
    return fnmatch(str(value), pat)


def _load_fragment(path: Path) -> Fragment:
    raw, body = read_document(path)
    if "section" not in raw or not body.strip():
        raise ValueError(f"{path.name}: framing must define 'section' and a body")
    requires = raw.get("requires") or {}
    # Normalize scalar values to single-element lists so requires entries may be
    # written as either `key: value` or `key: [a, b]`.
    requires = {k: v if isinstance(v, list) else [v] for k, v in requires.items()}
    return Fragment(
        id=path.stem,
        section=raw["section"],
        body=paragraphs(body),
        requires=requires,
        order=raw.get("order", 100),
        proofs=list(raw.get("proofs") or []),
    )


def load_framings() -> Dict[str, Fragment]:
    """All fragments from ``framing/``, keyed by id (filename stem)."""
    return {p.stem: _load_fragment(p) for p in sorted(FRAMING_DIR.glob("*.md"))}


FRAMING: Dict[str, Fragment] = load_framings()


def active_fragments(config: Dict) -> List[Fragment]:
    """Fragments whose ``requires`` are satisfied by ``config``, sorted for
    rendering (by section, then ``order``, then ``id`` for stability)."""
    active = [f for f in FRAMING.values() if f.matches(config)]
    return sorted(active, key=lambda f: (f.section, f.order, f.id))


# ─── Rendering (which fragments the paper sees, for a given run) ──────────────


def newest_experiment() -> Optional[str]:
    """Experiment name of the most recently created run, or ``None``."""
    stems = experiment_stems()
    best_cmd, best_key = "", ""
    for cfg_path in glob.glob(str(RUNS_DIR / "*" / "config.json")):
        try:
            cfg = json.load(open(cfg_path))
        except (OSError, ValueError):
            continue
        key = cfg.get("created") or str(os.path.getmtime(cfg_path))
        if key > best_key:
            best_cmd, best_key = cfg.get("command", ""), key
    name = experiment_name(best_cmd, stems) if best_cmd else None
    return name or None


def resolve_config(experiment: str, thread: Optional[str] = None) -> Dict:
    """Flat config dict for an experiment (extends chain resolved, legacy keys
    such as ``head_type`` translated), augmented with derived keys that
    fragments can gate on. ``thread`` is the paper being built (default: the
    default thread)."""
    path = EXP_DIR / f"{experiment}.yml"
    if not path.exists():
        raise FileNotFoundError(f"no experiment '{experiment}' at {path}")
    config = rename_legacy_config(load_rendered_config(path, experiments_dir=EXP_DIR))
    return _augment({**config, "thread": thread})


def _encoder_traits(encoder: str) -> Dict[str, bool]:
    """The encoder profile's traits, read off the registry rather than its name
    (praxis/encoders/__init__.py, ``encoder_traits``). Imported here, not at the
    top, so the framing module stays importable without torch."""
    from praxis.encoders import encoder_traits

    return encoder_traits(encoder)


def _classifier_traits(classifier: str) -> Dict[str, bool]:
    """The classifier profile's traits, read off the registry rather than its
    name (praxis/classifiers/__init__.py, ``classifier_traits``). Imported here,
    not at the top, for the same reason ``_encoder_traits`` is."""
    from praxis.classifiers import classifier_traits

    if not classifier:
        return {
            "harmonic_field": False,
            "distance_readout": False,
            "conditional_delta": False,
        }
    return classifier_traits(classifier)


def _folds_depth(config: Dict) -> bool:
    """Whether the halting profile runs one function at every loop (praxis/halting,
    ``folds_depth``). Imported here, not at the top, like ``_encoder_traits``."""
    from types import SimpleNamespace

    from praxis.halting import folds_depth

    return folds_depth(SimpleNamespace(halting_type=config.get("halting_type")))


def _attention_sinks(config: Dict) -> Dict[str, bool]:
    """Which attention sinks the profile builds - ghostmax at the head, dropoff
    at the causal tip - asked of the attention registry. Imported here, not at
    the top, like ``_encoder_traits``."""
    from praxis.attention import uses_dropoff, uses_ghostmax

    attention = config.get("attention_type")
    return {"ghostmax": uses_ghostmax(attention), "dropoff": uses_dropoff(attention)}


def _activation_traits(config: Dict) -> Dict:
    """The run's activation as a combination type and the names it holds
    (praxis/activations, ``activation_traits``): ``activation_type`` may be a
    bare name or a ``{type, values}`` mapping, and a fragment gates on neither
    spelling. Imported here, not at the top, like ``_encoder_traits``."""
    from praxis.activations import activation_traits

    return activation_traits(config.get("activation_type"))


def _augment(config: Dict) -> Dict:
    """Add config-derived gate keys the raw YAML doesn't carry, so a fragment can
    gate on a semantic ("is this run doing X?") rather than one literal value.
    Several of these are deliberately OR'd across keys, because one capability
    shows up under more than one config (the matcher itself only ORs within a
    single key)."""
    derived: Dict = {}

    # Which paper is being built. Not a property of the run, but gated on the
    # same way: thesis prose names its thread, mechanism prose does not.
    derived["thread"] = config.get("thread") or DEFAULT_THREAD

    # recurrent_steps: how many times the same physical layers are revisited. The
    # decoder loops ``depth`` times over ``num_layers`` experts, so depth>num_layers
    # means weights are reused across depth (e.g. calm-d's 2 layers x 4 steps).
    depth, layers = config.get("depth"), config.get("num_layers")
    if isinstance(depth, int) and isinstance(layers, int) and 0 < layers < depth:
        derived["recurrent"] = True
        derived["recurrent_steps"] = depth // layers
    else:
        derived["recurrent"] = False

    # Whether every loop computes one function (a fixed-point solve), asked of
    # the halting registry. The recurrent watch describes a loop re-formed under
    # a per-depth modulation, which such a loop by construction is not.
    derived["folds_depth"] = _folds_depth(config)

    # Which attention sinks exist. Ghostmax runs on most attention profiles,
    # dropoff on few, and the outer-representation passage describes both.
    sinks = _attention_sinks(config)
    derived["uses_ghostmax"] = sinks["ghostmax"]
    derived["uses_dropoff"] = sinks["dropoff"]

    # Which activations the run holds and how they combine, whichever way the
    # config spelled it: a wrapped Serpent is still Serpent.
    activation = _activation_traits(config)
    derived["activations"] = list(activation["names"])
    derived["activation_mode"] = activation["type"]

    # Section 6's category bullets each name the run's member: which trainer
    # (backpropagation unless the config says otherwise), whether a remote-expert
    # pool runs beside it (its experts train themselves layer-wise), and which
    # family of output head.
    trainer = str(config.get("trainer_type") or "backpropagation")
    derived["trainer_family"] = (
        "mono_forward" if trainer.startswith("mono_forward") else "backpropagation"
    )
    derived["expert_pool"] = str(config.get("orchestration_type") or "").startswith(
        "swarm"
    )
    head = str(config.get("classifier_type") or "forward")
    derived["head_family"] = (
        "harmonic"
        if head == "harmonic" or head.startswith("crystal")
        else "prismatic" if head.startswith("prismatic") else "linear"
    )

    # Harmonic latent space = a harmonic/crystal-bearing classifier OR the CALM
    # codec.
    classifier = str(config.get("classifier_type", ""))
    encoder = str(config.get("encoder_type", ""))
    traits = _encoder_traits(encoder)
    # Whether a harmonic FIELD is actually built, asked of the registry rather
    # than matched on the profile's name: prismatic10 is in that family and has
    # no stem, and Section 3.2 describes a field the run would not have.
    classifier_built = _classifier_traits(classifier)
    derived["has_harmonic_field"] = classifier_built["harmonic_field"]
    # Whether that field carries an input-conditional delta (the variance axis
    # of Section 3), so prose about the delta is claimed only where built.
    derived["has_field_delta"] = classifier_built["conditional_delta"]
    derived["field_carrier"] = (
        "classifier"
        if classifier_built["harmonic_field"]
        else ("encoder" if traits["harmonic_bottleneck"] else "none")
    )
    # prismatic is prefix-matched: prismatic3/prismatic4 carry the same
    # harmonic fields as the base classifier. The harmonic-bottleneck Abstractinator
    # counts too - its latent is quantized harmonic amplitudes.
    # Whether the run's representation is harmonic in the paper's strict sense
    # (Definitions: fixed lattice, frozen phases, learned amplitudes): a built
    # field, a CALM codec, or the harmonic-bottleneck quantizer. Periodic parts
    # with learned frequencies or content phases (Serpent, rotary encoding) do
    # not count; inlines/harmonic_carriers says what they are instead.
    derived["harmonic_representation"] = (
        classifier_built["harmonic_field"]
        or encoder.startswith("calm")
        or traits["harmonic_bottleneck"]
    )
    derived["uses_harmonic_latent"] = (
        classifier in ("harmonic", "crystal", "crystal_harmonic")
        or classifier.startswith("prismatic")
        or encoder.startswith("calm")
        or traits["harmonic_bottleneck"]
    )

    # codec_mode: which input representation the harmonic section opens on -
    # a CALM continuous-latent codec, a byte-latent (BLT) patching bottleneck,
    # or plain (sub)word tokenization with no codec. Exactly one, so the three
    # section-3.1 fragments are mutually exclusive.
    if encoder.startswith("calm"):
        derived["codec_mode"] = "calm"
    elif encoder.startswith("byte") or traits["abstractinator"]:
        # Abstractinator subclasses ByteLatentEncoder (BLT + residual VQ), so it
        # opens the same section-3.1 fragment as the plain byte-latent encoders.
        derived["codec_mode"] = "byte_latent"
    else:
        derived["codec_mode"] = "standard"

    # Abstractinator (byte-latent + residual-VQ bottleneck) gates an addendum to
    # the byte-latent codec section: residual codes written into the encoder.
    derived["uses_abstractinator"] = traits["abstractinator"]

    # The harmonic-bottleneck Abstractinator: residual codes read as amplitudes
    # in the CALM standing-wave basis. Swaps the addendum's conjecture fragment
    # for the one that states the conjecture is being run.
    derived["uses_harmonic_bottleneck"] = traits["harmonic_bottleneck"]

    # The Abstractinator run that carries a SECOND codec: CALM's autoencoder
    # beside the residual quantizer, over the same patch features. Gates the
    # order-13 addendum, which describes the paired construction rather than
    # the single bottleneck the order-12 fragments cover.
    derived["uses_calm_arm"] = traits["calm_arm"]

    # HALO objective: a distance-to-centroid loss in embedding space (a shell
    # of consensus + an origin abstain sink) rather than cross-entropy.
    derived["uses_halo"] = str(config.get("loss_func", "")) == "halo"

    return {**config, **derived}


def _section_macro(section: str) -> str:
    """Section anchor -> macro name, e.g. 'harmonic' -> 'paperFramingHarmonic'."""
    camel = "".join(p.capitalize() for p in section.replace("_", "-").split("-"))
    return f"paperFraming{camel}"


def render(config: Dict) -> Tuple[str, Dict]:
    """The framing.tex body and a summary, for one run's resolved config."""
    active = active_fragments(config)
    sections: Dict[str, List[str]] = {}
    rendered_proofs: set = set()
    for frag in active:
        block = frag.body
        # Inline proofs: render each cited proof once, beside its first active
        # framing ("you get what you give" - the live framing pulls in its proof).
        for pkey in frag.proofs:
            if pkey in rendered_proofs:
                continue
            proof = PROOFS.get(pkey)
            if proof is not None:
                block += "\n\n" + render_proof(proof)
                rendered_proofs.add(pkey)
        sections.setdefault(frag.section, []).append(block)

    lines = ["% Generated by praxis/pillars/framing - do not edit by hand."]
    for key, name in SWITCHES.items():
        lines.append(f"\\{name}{'true' if config.get(key) else 'false'}")
    for section, blocks in sorted(sections.items()):
        bodies = "\n\n".join(blocks)
        lines.append(f"\\newcommand{{\\{_section_macro(section)}}}{{%\n{bodies}\n}}")

    section_ids: Dict[str, List[str]] = {}
    for frag in active:
        section_ids.setdefault(frag.section, []).append(frag.id)
    summary = {
        "active": [f.id for f in active],
        "skipped": [fid for fid in FRAMING if fid not in {f.id for f in active}],
        "sections": section_ids,
        "proofs": sorted(rendered_proofs),
    }
    return "\n".join(lines) + "\n", summary


def export_framing(
    experiment: Optional[str] = None, thread: Optional[str] = None
) -> Dict:
    """Resolve the run's active fragments and write research/framing.tex.
    ``experiment`` defaults to the newest run's, ``thread`` to the default
    thread. Returns a summary dict."""
    if experiment is None:
        experiment = newest_experiment()
    if not experiment:
        raise ValueError("could not determine an experiment (none found)")
    body, summary = render(resolve_config(experiment, thread))
    OUT_PATH.write_text(body)
    summary["experiment"] = experiment
    return summary
