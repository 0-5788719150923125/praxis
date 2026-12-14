"""The measured values the paper drops into its own prose.

Each of these reports a reading the body promises: the copy gain a frozen
attention geometry is predicted not to earn, the bottleneck's second pole, and
the density profile's steepening. An inline's sentence is prose, so it is
pinned - a typo here reaches the PDF - and so is the rule that an unmeasured
run leaves its paragraph alone.
"""

import pytest

from praxis.pillars.inlines import INLINES, PROVIDERS

MEASURED = {
    "copy-gain": ("copy_gain", 0.37),
    "trunk-swap": ("trunk_swap", 0.0006),
    "depth-tilt": ("depth_tilt_slope", -0.12),
}


@pytest.mark.parametrize("edit_id", sorted(MEASURED))
def test_a_measured_value_lands_in_the_sentence(edit_id, monkeypatch):
    provider, value = MEASURED[edit_id]
    monkeypatch.setitem(PROVIDERS, provider, lambda: value)
    body = INLINES[edit_id].resolve()
    assert body.startswith(" ")  # joins the sentence before it
    assert "{value" not in body  # the value was written in
    assert "current run" in body


@pytest.mark.parametrize("edit_id", sorted(MEASURED))
def test_an_unmeasured_run_leaves_the_paragraph_alone(edit_id, monkeypatch):
    provider, _ = MEASURED[edit_id]
    monkeypatch.setitem(PROVIDERS, provider, lambda: None)
    assert INLINES[edit_id].resolve() is None
    assert INLINES[edit_id].fallback == ""


def test_the_field_instance_names_who_builds_the_field(monkeypatch):
    """Section 3.2 describes a multiplicative field. The sentence that says
    whose instance it is has to follow the registry, not the profile's family."""
    import praxis.pillars.framing as framing

    monkeypatch.setattr(framing, "newest_experiment", lambda: "run")
    for carrier, expected in (
        ("classifier", "builds that field"),
        ("encoder", "builds no such field"),
        ("none", "builds neither"),
    ):
        monkeypatch.setattr(
            framing, "resolve_config", lambda _e, c=carrier: {"field_carrier": c}
        )
        assert expected in INLINES["field-instance"].resolve()


def test_the_delta_is_claimed_only_where_a_field_builds_one(monkeypatch):
    """A plain harmonic head builds a static field: the variance paragraph must
    say its delta is empty rather than describe one. A prismatic head builds
    the delta inside its arms, which a non-recursive trait read missed."""
    import praxis.pillars.framing as framing

    monkeypatch.setattr(framing, "newest_experiment", lambda: "run")
    for classifier, expected in (
        ("harmonic", "builds no delta"),
        ("harmonic_conditional", "builds this delta"),
        ("prismatic", "builds this delta"),
        ("forward", ""),
        ("prismatic10", ""),
    ):
        monkeypatch.setattr(
            framing,
            "resolve_config",
            lambda _e, c=classifier: {"classifier_type": c},
        )
        got = INLINES["delta-instance"].resolve()
        assert (expected in got) if expected else got == "", (classifier, got)


def test_the_equilibrium_reading_needs_both_neighbor_readings(monkeypatch):
    import praxis.pillars.inlines as inlines

    values = {"halting/train_time_residual": 0.0, "halting/train_pair_residual": 0.2}
    monkeypatch.setattr(inlines, "_latest_metric", values.get)
    sentence = inlines.PROVIDERS["equilibrium_reading"]()
    # A zero distance is a reading, not a missing one.
    assert "0.00" in sentence and "0.20" in sentence and "turns" not in sentence
    monkeypatch.setattr(inlines, "_latest_metric", {}.get)
    assert inlines.PROVIDERS["equilibrium_reading"]() is None


def test_the_loop_history_reading_reports_what_was_logged(monkeypatch):
    import praxis.pillars.inlines as inlines

    values = {"loop_history_alpha_abs": 0.0068, "loop_history_pushing": 0.32}
    monkeypatch.setattr(inlines, "_latest_metric", values.get)
    sentence = INLINES["loop-history-reading"].resolve()
    assert sentence.startswith(" On the current run")
    assert "0.007" in sentence and "32\\%" in sentence and "bits" not in sentence
    values["val_history_swap"] = 0.0027
    assert "0.003\\) bits per token" in INLINES["loop-history-reading"].resolve()
    monkeypatch.setattr(inlines, "_latest_metric", {}.get)
    assert INLINES["loop-history-reading"].resolve() is None


def test_a_solved_loop_gets_a_solve_caption():
    from praxis.pillars.halting import figure_tex

    solved = figure_tex("f.png", "run", "0123abcde", {"halting/max_loops": 32, "halting/eval_converged": 0.9})
    assert "Loops per solve" in solved and "schedule" not in solved.replace("sampled schedule", "")
    assert "run (\\texttt{0123abcde})" in solved
    gated = figure_tex("f.png", "run", "0123abcde", {"halting/max_loops": 6, "halting/halt_rate": 0.3})
    assert "\\emph{schedule}" in gated


def test_the_carriers_sentence_names_what_the_run_builds(monkeypatch):
    import praxis.pillars.framing as framing
    import praxis.pillars.inlines as inlines
    from praxis.pillars.framing import _augment

    def run(**config):
        cfg = _augment({"encoder_type": "byte_latent_conv", "classifier_type": "forward", **config})
        monkeypatch.setattr(framing, "newest_experiment", lambda: "x")
        monkeypatch.setattr(framing, "resolve_config", lambda _: cfg)
        return inlines.PROVIDERS["harmonic_carriers"]()

    plain = run(encoding_type="rope", activation_type="serpent")
    assert "builds neither" in plain and "rotary" in plain and "Serpent" in plain
    assert "periodic, not harmonic" in plain
    wrapped = run(activation_type={"type": "loop_history", "values": ["serpent"]})
    assert "Serpent" in wrapped
    mixed = run(activation_type={"type": "mix", "values": ["gelu", "serpent"]})
    assert "nonlinearity" not in mixed  # a mixture is not "its nonlinearity, X"
    field = run(classifier_type="prismatic9", activation_type="gelu", encoding_type="alibi")
    assert "builds the harmonic head's field" in field and "builds neither" not in field
    assert "rotary" not in field and "nonlinearity" not in field


def test_every_macro_the_build_may_omit_has_a_fallback():
    """An inline whose provider has no value, and a section with no active
    fragment, define nothing: without a fallback in main.tex the paper stops
    compiling on exactly the runs that have not measured the value yet."""
    from pathlib import Path

    from praxis.pillars.framing import FRAMING, _section_macro

    main = (Path(__file__).parents[2] / "research" / "main.tex").read_text()
    macros = {edit.macro for edit in INLINES.values()}
    macros |= {_section_macro(fragment.section) for fragment in FRAMING.values()}
    missing = sorted(m for m in macros if f"\\providecommand{{\\{m}}}" not in main)
    assert not missing, f"no \\providecommand fallback in main.tex for: {missing}"


def test_a_sentence_keeps_its_latex_braces(monkeypatch):
    """Only ``{value}`` is filled in; a sentence may hold any other LaTeX."""
    from praxis.pillars.inlines import InlineEdit

    monkeypatch.setitem(PROVIDERS, "stub", lambda: 0.5)
    edit = InlineEdit(
        id="stub",
        macro="paperStub",
        provider="stub",
        fallback="",
        sentence=r"It reads \textit{about} \(10^{2}\) and {value:.2f}.",
    )
    assert edit.resolve() == r" It reads \textit{about} \(10^{2}\) and 0.50."
    bare = InlineEdit(id="stub", macro="paperStub", provider="stub", fallback="")
    assert bare.resolve() == "0.5"
