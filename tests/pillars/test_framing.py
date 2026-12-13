"""Framing fragments: the conditionally-rendered prose behind \\paperFraming*.

The invariant these guard is the one the pillars system exists to enforce - the
paper never claims machinery the run does not have. Four fragment families are
mutually exclusive across ``codec_mode`` (a run has exactly one input
representation), and a run that matched two of them, or none, would either
contradict itself or drop a paragraph the surrounding prose depends on.

The codec paragraphs used to live inline in body.tex and named CALM outright,
so a byte-latent run was told about a reconstructing codec it does not carry.

Experiment-driven cases read experiments/*.yml, which is gitignored apart from
a few committed references; a case whose experiment is missing skips.
"""

import re

import pytest

from praxis import registry
from praxis.pillars.framing import FRAMING, REPO_ROOT, active_fragments, resolve_config


def _config(experiment):
    try:
        return resolve_config(experiment)
    except FileNotFoundError as exc:
        pytest.skip(f"{exc} (experiments/*.yml is machine-local)")


# One fragment from each family must fire, and only one. Keyed by the section
# anchor the family renders into.
EXCLUSIVE_SECTIONS = ["abstract", "intro", "outer", "flip"]

# Representative experiments covering all three codec modes.
CODEC_EXPERIMENTS = {
    "calm-d": "calm",
    "calm-e": "byte_latent",
    "abstractinator-f": "byte_latent",
    "gpt2-1": "standard",
}


@pytest.mark.parametrize("experiment,expected_mode", CODEC_EXPERIMENTS.items())
def test_codec_mode_resolves_as_expected(experiment, expected_mode):
    assert _config(experiment)["codec_mode"] == expected_mode


@pytest.mark.parametrize("experiment", CODEC_EXPERIMENTS)
@pytest.mark.parametrize("section", EXCLUSIVE_SECTIONS)
def test_exactly_one_variant_per_exclusive_section(experiment, section):
    active = [
        f.id for f in active_fragments(_config(experiment)) if f.section == section
    ]
    assert (
        len(active) == 1
    ), f"{experiment}/{section}: expected 1 fragment, got {active}"


@pytest.mark.parametrize("experiment", CODEC_EXPERIMENTS)
def test_temperature_mechanism_never_doubles_up(experiment):
    """The temperature fragments each close on the same summarizing sentence, so
    at most one may fire. Zero is fine - the body's general claim stands alone.
    Other manifold subsections (e.g. manifold-which-variance) are independent."""
    active = [
        f.id
        for f in active_fragments(_config(experiment))
        if f.id.startswith("manifold-temperature-")
    ]
    assert len(active) <= 1, f"{experiment}: temperature fragments collide: {active}"


def test_every_exclusive_family_covers_all_codec_modes():
    """A codec_mode with no variant would silently drop the paragraph, which is
    how a gap gets shipped: the build succeeds and the section just vanishes."""
    for section in EXCLUSIVE_SECTIONS:
        covered = set()
        for frag in FRAMING.values():
            if frag.section == section:
                covered.update(frag.requires.get("codec_mode", []))
        missing = {"calm", "byte_latent", "standard"} - covered
        assert not missing, f"section '{section}' has no fragment for {missing}"


def test_every_mtp_type_has_a_mechanism_paragraph():
    """The multi-token family opens with a generic intro (order 13) and follows
    it with one mechanism paragraph per mtp_type (order 14). A mode with no
    paragraph inherits only the intro, which cannot describe every bank at once -
    that is how the transformer and conv banks came to be described by prose
    written for a shared-parameter pool."""

    modes = set(registry.namespace("mtp")) | {"vear", "serpent_rnn"}
    covered = {
        m
        for frag in FRAMING.values()
        for m in frag.requires.get("mtp_type", [])
        if m != "*"
    }
    assert (
        not modes - covered
    ), f"mtp_type with no mechanism paragraph: {modes - covered}"


# ─── Prose lint: stock phrases a reader notices ──────────────────────────────
#
# Counted per RENDERED paper (the fragments this run activates + the thread's
# prose), never globally: the codec_mode variants of one family are
# alternates that deliberately share parallel phrasing, and only one of them ever
# reaches a reader. Three separate "is not a metaphor" assertions shipped in the
# first nine pages before anyone counted them, which is what this guards.

STOCK_PHRASES = {
    # Asserting that something is not figurative. Once is emphasis; twice is a
    # tic, and the reader starts hearing the crutch instead of the claim.
    r"not (a |in )metaphor": 1,
    # Same reflex, milder: "X makes this literal". The variants of it live in
    # fragments that rarely co-fire, so the cap is where a regression would land.
    r"makes (this|the [a-z-]+ [a-z]+) literal|implements this literally": 2,
}


def _rendered_prose(experiment: str) -> str:
    """Everything a reader of this run's PDF actually sees, minus TikZ."""
    parts = [f.body for f in active_fragments(_config(experiment))]
    parts += [
        prose for _, prose in registry.lookup("threads", "blind_watchmaking").components
    ]
    blob = "\n".join(parts)
    return re.sub(
        r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", " ", blob, flags=re.S
    )


@pytest.mark.parametrize("experiment", CODEC_EXPERIMENTS)
@pytest.mark.parametrize("pattern,limit", STOCK_PHRASES.items())
def test_stock_phrases_stay_under_limit(experiment, pattern, limit):
    hits = re.findall(pattern, _rendered_prose(experiment), re.I)
    assert len(hits) <= limit, (
        f"{experiment}: /{pattern}/ appears {len(hits)}x (limit {limit}). "
        "Say the specific thing instead of reaching for the stock assertion."
    )


@pytest.mark.parametrize(
    "experiment,paired",
    [("abstractinator-p", True), ("abstractinator-o", False), ("calm-d", False)],
)
def test_the_calm_arm_addendum_gates_on_the_paired_codec(experiment, paired):
    """The order-13 addendum describes TWO codecs over one patch. It must not
    fire for an Abstractinator carrying only the quantizer, or for a CALM run
    carrying only the autoencoder - either would claim a pairing the run does
    not have."""
    cfg = _config(experiment)
    ids = {f.id for f in active_fragments(cfg)}
    assert cfg["uses_calm_arm"] is paired
    assert ("harmonic-calm-arm-abstractinator" in ids) is paired


def test_no_experiment_names_hardcoded_in_fragment_prose():
    """Fragment bodies must not name specific runs - the paper is rebuilt per
    run, so 'in calm-d, two physical layers' is wrong on every other run. Counts
    that vary belong in inlines (paperPhysicalLayers, paperRecurrentSteps)."""
    # Experiment stems like calm-d, abstractinator-f, small-b, gpt2-1.
    pattern = re.compile(r"\b(calm|abstractinator|small|gpt2)-[a-z0-9]\b", re.I)
    offenders = {
        fid: pattern.findall(frag.body)
        for fid, frag in FRAMING.items()
        if pattern.search(frag.body)
    }
    assert not offenders, f"fragment prose names specific runs: {offenders}"


def test_a_field_claim_needs_a_field_not_a_family_name():
    """Section 3.2 describes a multiplicative harmonic field. The gate that
    admits it must ask the registry what a profile builds: prismatic10 is in the
    prismatic family and has no stem, and the bare crystal classifier has none
    either, so neither may carry the claim."""
    from praxis.pillars.framing import _augment

    def gate(classifier, encoder="abstractinator_v1"):
        return _augment({"classifier_type": classifier, "encoder_type": encoder})

    assert gate("prismatic9")["has_harmonic_field"] is True
    assert gate("prismatic9")["field_carrier"] == "classifier"
    assert gate("prismatic10")["has_harmonic_field"] is False
    assert gate("crystal")["has_harmonic_field"] is False
    # The harmonic latent itself survives: this run's is in the encoder.
    assert gate("crystal")["field_carrier"] == "encoder"
    assert gate("crystal")["uses_harmonic_latent"] is True
    # And a run with neither says so.
    assert gate("forward", "byte_latent")["field_carrier"] == "none"


def _fired(**config):
    from praxis.pillars.framing import _augment

    base = {"encoder_type": "byte_latent_conv", "classifier_type": "forward"}
    return {f.id for f in active_fragments(_augment({**base, **config}))}


def test_a_solved_loop_replaces_the_recurrent_watch():
    """The recurrent watch describes a loop re-formed under per-depth modulation;
    an equilibrium loop runs one function at every turn, so its own fragment
    takes the place, and neither KL fragment fires."""
    solved = _fired(halting_type="equilibrium", depth=32, num_layers=1)
    assert "halting-equilibrium" in solved
    assert not solved & {"recurrent-watch", "halting-trinary", "halting-reinject"}
    unrolled = _fired(halting_type="kl", depth=6, num_layers=1)
    assert {"recurrent-watch", "halting-trinary"} <= unrolled
    assert not unrolled & {"halting-equilibrium", "halting-log-prior"}


def test_every_kl_profile_reports_its_gate_and_only_its_own_changes():
    log = _fired(halting_type="kl_log", depth=18, num_layers=1)
    assert {"halting-trinary", "halting-log-prior"} <= log
    assert "halting-reinject" not in log
    reinject = _fired(halting_type="kl_log_reinject", depth=18, num_layers=1)
    assert {"halting-trinary", "halting-log-prior", "halting-reinject"} <= reinject


def test_the_patch_stream_names_a_harmonic_head_only_when_one_is_built():
    assert "harmonic-codec-bytelatent-field" not in _fired()
    assert "harmonic-codec-bytelatent-field" in _fired(classifier_type="prismatic9")


def test_serpent_is_reported_where_it_runs():
    assert "activation-serpent" in _fired(activation_type="serpent")
    assert "activation-serpent" not in _fired(activation_type="gelu")
    # However the config spells it: a wrapped or mixed Serpent is still Serpent.
    for spec in (
        {"type": "loop_history", "values": ["serpent"]},
        {"type": "mix", "values": ["gelu", "serpent"]},
    ):
        assert "activation-serpent" in _fired(activation_type=spec)


def test_the_loop_history_read_is_reported_inside_a_solved_loop():
    """Its prose is about fixed points, so it needs both the read and a loop
    that is solved to one."""
    read = {"type": "loop_history", "values": ["serpent"]}
    solved = dict(halting_type="equilibrium", depth=32, num_layers=1)
    assert "activation-loop-history" in _fired(activation_type=read, **solved)
    assert "activation-loop-history" not in _fired(activation_type="serpent", **solved)
    unrolled = _fired(activation_type=read, halting_type="kl", depth=6, num_layers=1)
    assert "activation-loop-history" not in unrolled


def test_codec_only_prose_needs_the_codec():
    """The library-of-Babel reading and the reconstruction-and-prediction
    duality are claims about CALM's reconstructing patch latent."""
    for fid in ("library-calm", "seam-calm"):
        assert fid not in _fired()
        assert fid in _fired(encoder_type="calm_byte_small")


def test_harmonic_means_the_strict_sense():
    """Rotary encoding and a periodic activation oscillate; only a field or a
    harmonic codec makes the representation harmonic."""
    from praxis.pillars.framing import _augment

    base = {"encoder_type": "byte_latent_conv", "classifier_type": "forward"}
    assert not _augment({**base, "encoding_type": "rope", "activation_type": "serpent"})[
        "harmonic_representation"
    ]
    assert _augment({**base, "classifier_type": "prismatic9"})["harmonic_representation"]
    assert _augment({**base, "encoder_type": "calm_byte_small"})["harmonic_representation"]
    assert "definitions-carriers" in _fired()


def test_attention_sinks_are_claimed_only_where_built():
    """Ghostmax runs on most attention profiles and dropoff on few, so the
    ghostmax section, the outer-representation passage and its mask figure
    gate on switches read off the attention registry, not off profile names."""
    from praxis.pillars.framing import _augment, render

    base = {"encoder_type": "byte_latent_conv", "classifier_type": "forward"}

    def sinks(attention):
        config = _augment({**base, "attention_type": attention})
        lines = render(config)[0].splitlines()
        section = "attention-sink" in {f.id for f in active_fragments(config)}
        return lines[1], lines[2], section

    ghost_only = ("\\paperGhostmaxtrue", "\\paperDropofffalse", True)
    both = ("\\paperGhostmaxtrue", "\\paperDropofftrue", True)
    neither = ("\\paperGhostmaxfalse", "\\paperDropofffalse", False)
    # A config spells it self_attention; causal is an alias of the same class.
    assert sinks("self_attention") == ghost_only
    assert sinks("causal") == ghost_only
    assert sinks("kuramoto") == ghost_only
    assert sinks("kaleido_12_zoom") == ghost_only
    assert sinks("self_attention_dropoff_always") == both
    assert sinks("arc_single_dropoff_nomem") == both
    assert sinks("kaleido_12_zoom_dropoff_always") == both
    # SSOG declines the ghost on purpose; these never had one.
    for attention in ("arc_ssog", "ssog", "gated_delta", "modular", "vanilla"):
        assert sinks(attention) == neither, attention

    main = (REPO_ROOT / "research" / "main.tex").read_text()
    assert "\\newif\\ifpaperGhostmax" in main and "\\newif\\ifpaperDropoff" in main
    # Every rendered "outer (ours)" sits behind the switch.
    prose = FRAMING["rim-masks-figure"].body
    hits = list(re.finditer(r"[Oo]uter \(ours\)", prose))
    assert hits
    for match in hits:
        before = prose[: match.start()].removesuffix("\\textbf{").rstrip()
        assert before.endswith("\\ifpaperDropoff")


def test_framework_bullets_name_exactly_one_member_of_each_category():
    """Section 6 lists every supported family per category and names the run's
    own from a bank of clauses; exactly one clause fires per bank."""
    from praxis.pillars.framing import _augment

    cases = {
        ("byte_latent_conv", None, None, "forward"): (
            "bytelatent", "backprop", "linear"),
        ("byte_latent_conv", None, "swarm", "harmonic"): (
            "bytelatent", "backprop-pool", "harmonic"),
        ("calm_byte", "mono_forward", None, "prismatic3"): (
            "calm", "monoforward", "prismatic"),
        ("abstractinator_v2", None, None, "crystal"): (
            "abstractinator", "backprop", "harmonic"),
        ("", None, None, None): ("tokens", "backprop", "linear"),
    }
    for (encoder, trainer, orchestration, head), want in cases.items():
        config = {"encoder_type": encoder, "attention_type": "self_attention"}
        for key, value in (("trainer_type", trainer),
                           ("orchestration_type", orchestration),
                           ("classifier_type", head)):
            if value is not None:
                config[key] = value
        ids = {f.id for f in active_fragments(_augment(config))}
        for bank, member in zip(("run-representation", "run-training", "run-head"), want):
            hits = sorted(i for i in ids if i.startswith(bank + "-"))
            assert hits == [f"{bank}-{member}"], (config, hits)
        for bullet in ("framework-representation", "framework-training", "framework-heads"):
            assert bullet in ids


def test_interference_falsifier_is_claimed_only_with_a_field():
    """The dashboard falsifier reads a field's static grid and delta, so it is
    switched on the run building one; every run gets the code-shape read."""
    from praxis.pillars.framing import _augment, render

    base = {"encoder_type": "byte_latent_conv", "attention_type": "self_attention"}
    for classifier, switch in (("forward", "false"), ("harmonic", "true")):
        lines = render(_augment({**base, "classifier_type": classifier}))[0]
        assert f"\\paperHarmonic{switch}" in lines.splitlines()[:5], classifier
    main = (REPO_ROOT / "research" / "main.tex").read_text()
    assert "\\newif\\ifpaperHarmonic" in main
    fragment = (REPO_ROOT / "praxis/pillars/framing/interference-capacity.md").read_text()
    gated = fragment.split("\\ifpaperHarmonic", 1)[1].split("\\fi", 1)[0]
    assert "on the dashboard already" in gated
    assert "code-shape" in fragment.split("\\fi", 1)[1]


def test_the_body_does_not_claim_every_run_or_cite_everything():
    body = (REPO_ROOT / "research" / "body.tex").read_text()
    assert "In Praxis the amplitudes are learned" not in body
    assert "\\nocite{*}" not in re.sub(r"(?m)%.*$", "", body)


def _body_hooks():
    """body.tex above the generated appendix, comments and blank lines dropped."""
    body = (REPO_ROOT / "research" / "body.tex").read_text()
    skeleton = body.split("\\ifpaperRuns", 1)[0]
    return [
        line.strip()
        for line in skeleton.splitlines()
        if line.strip() and not line.lstrip().startswith("%")
    ]


def test_the_body_is_hooks_and_holds_no_prose():
    """Text in body.tex reaches every thread, so above the appendix it is one
    macro per line and nothing else. Prose goes in a fragment."""
    for line in _body_hooks():
        assert re.fullmatch(r"\\paper[A-Za-z]+", line), f"not a hook: {line[:70]}"


def test_every_section_has_a_fallback_and_a_place():
    """A fragment's ``section`` renders only if its macro is called, from
    body.tex or from other prose, and compiles on a clean checkout only if
    main.tex declares a fallback for it."""
    from praxis.pillars.framing import _section_macro

    main = (REPO_ROOT / "research" / "main.tex").read_text()
    callers = "\n".join(_body_hooks())
    callers += "\n".join(f.body for f in FRAMING.values())
    callers += "\n".join(
        prose
        for key in registry.namespace("threads")
        for _, prose in registry.lookup("threads", key).components
    )
    for section in sorted({f.section for f in FRAMING.values()}):
        macro = _section_macro(section)
        assert f"\\providecommand{{\\{macro}}}" in main, f"no fallback: {macro}"
        assert re.search(rf"\\{macro}(?![A-Za-z])", callers), f"never called: {macro}"


def test_thesis_prose_stays_with_its_thread():
    """A fragment with no claim on the run is one paper's argument, so it
    names that paper; under another thread none of them render."""
    from praxis.pillars.framing import _augment

    for fragment in FRAMING.values():
        assert fragment.requires, f"{fragment.id}: gate on the run or name a thread"

    base = {"encoder_type": "byte_latent_conv", "attention_type": "self_attention"}
    ours = {f.id for f in active_fragments(_augment(base))}
    theirs = {f.id for f in active_fragments(_augment({**base, "thread": "other"}))}
    assert "definitions-vocabulary" in ours and "limitations" in ours
    for name in theirs:
        assert "thread" not in FRAMING[name].requires
    assert not any(FRAMING[name].body.startswith("\\section") for name in theirs)


def test_unbuilt_mechanisms_are_not_defined_or_drawn():
    """A run without an attention sink gets neither its definition nor the
    mask figure; the delta's sizing detail needs a delta."""
    from praxis.pillars.framing import _augment

    def fired(**config):
        base = {"encoder_type": "byte_latent_conv", "classifier_type": "forward"}
        return {f.id for f in active_fragments(_augment({**base, **config}))}

    sinks = {"definitions-ghostmax", "rim-sinks-head", "rim-masks-figure"}
    assert sinks <= fired(attention_type="self_attention")
    assert not (sinks | {"rim-sinks-both"}) & fired(attention_type="vanilla")
    both = fired(attention_type="self_attention_dropoff_always")
    assert {"definitions-dropoff", "rim-sinks-both"} <= both
    assert "rim-sinks-head" not in both
    detail = {"manifold-field-concentration", "manifold-delta-basis"}
    assert not detail & fired(attention_type="self_attention")
    assert "manifold-field" in fired(attention_type="self_attention")


def test_a_generated_figure_is_placed_once_per_run():
    """Two fragments may hold the same figure macro only if no run fires both;
    a second placement prints the figure twice under one label."""
    holders = {}
    for fragment in FRAMING.values():
        for macro in set(re.findall(r"\\paper[A-Za-z]+Figure", fragment.body)):
            holders.setdefault(macro, set()).add(fragment.id)
    shared = {macro: ids for macro, ids in holders.items() if len(ids) > 1}
    experiments = sorted((REPO_ROOT / "experiments").glob("*.yml"))
    assert experiments
    for path in experiments:
        fired = {f.id for f in active_fragments(resolve_config(path.stem))}
        for macro, ids in shared.items():
            assert len(ids & fired) <= 1, f"{path.stem}: {macro} placed by {ids & fired}"
