"""Paper threads: the outlines behind --title, and the prose they pull."""

import re

import pytest

from praxis import registry
from praxis.pillars import framing
from praxis.pillars.framing import (
    FRAMING,
    REPO_ROOT,
    Composer,
    Fragment,
    render,
    resolve_config,
    select,
    theses,
    thesis_switch,
)
from praxis.pillars.thread import DEFAULT_THREAD, Heading, Thread, resolve_thread

THREADS = {key: resolve_thread(key) for key in registry.namespace("threads")}
EXPERIMENTS = sorted(p.stem for p in (REPO_ROOT / "experiments").glob("*.yml"))
SPLICE = re.compile(r"\\paperPull\{([^{}]+)\}")


def _thread(**fields):
    base = dict(key="stub", title="Stub", subtitle="", pillars=("framing",))
    return Thread(**{**base, **fields})


def _library(monkeypatch, *fragments):
    monkeypatch.setattr(framing, "FRAMING", {f.id: f for f in fragments})


def test_the_default_thread_is_complete():
    thread = resolve_thread(None)
    assert thread.key == DEFAULT_THREAD
    for piece in ("abstract", "introduction", "conclusion"):
        assert thread.prose[piece].strip(), f"empty {piece}"


def test_unknown_thread_raises():
    with pytest.raises(KeyError):
        resolve_thread("nonexistent_theory")


def test_the_title_block_is_the_threads(tmp_path, monkeypatch):
    import praxis.pillars.thread as module

    monkeypatch.setattr(module, "TITLE_TEX", str(tmp_path / "title.tex"))
    module.write_title(_thread(title="A Title", subtitle="And More"))
    tex = (tmp_path / "title.tex").read_text()
    assert "{\\paperTitle}{A Title}" in tex and "{\\paperSubtitle}{And More}" in tex



def test_a_byline_replaces_the_run_authors(tmp_path, monkeypatch):
    import praxis.pillars.build as build

    tex = tmp_path / "authors.tex"
    monkeypatch.setattr(build, "_AUTHORS_TEX", str(tex))
    monkeypatch.setattr(build, "_CITATIONS_BIB", str(tmp_path / "citations.bib"))
    monkeypatch.setattr(build, "write_title", lambda t: {})
    monkeypatch.setattr(build, "_clear_unused", lambda p: [])
    signed = _thread(byline="A. Person, et al.", pillars=())
    monkeypatch.setattr(build, "resolve_thread", lambda t: signed)
    build.build_all(authors=["Run Author"])
    assert "{A. Person, et al.}" in tex.read_text()
    monkeypatch.setattr(build, "resolve_thread", lambda t: _thread(pillars=()))
    build.build_all(authors=["Run Author"])
    assert "{Run Author}" in tex.read_text()

# ─── Composing ───────────────────────────────────────────────────────────────


def test_a_tag_pulls_its_family_in_order_and_an_id_pulls_one(monkeypatch):
    _library(
        monkeypatch,
        Fragment(id="late", body="LATE", tags=("loop",), order=20),
        Fragment(id="early", body="EARLY", tags=("loop",), order=10),
        Fragment(id="other", body="OTHER"),
    )
    assert Composer(_thread(), {}).items(("loop",)) == "EARLY\n\nLATE"
    assert Composer(_thread(), {}).items(("other",)) == "OTHER"


def test_a_passage_prints_once_where_it_is_first_pulled(monkeypatch):
    _library(
        monkeypatch,
        Fragment(id="first", body="FIRST", tags=("loop",)),
        Fragment(id="second", body="SECOND", tags=("loop",)),
    )
    assert Composer(_thread(), {}).items(("second", "loop")) == "SECOND\n\nFIRST"


def test_a_heading_with_nothing_to_hold_is_left_out(monkeypatch):
    _library(monkeypatch, Fragment(id="gated", body="BODY", requires={"depth": ["6"]}))
    outline = (Heading("Outer", (Heading("Inner", ("gated",)),), label="outer"),)
    assert Composer(_thread(), {"depth": 1}).items(outline) == ""
    assert Composer(_thread(), {"depth": 6}).items(outline) == (
        "\\section{Outer}\n\\label{sec:outer}\n\n\\subsection{Inner}\n\nBODY"
    )


def test_prose_splices_other_prose(monkeypatch):
    _library(monkeypatch, Fragment(id="clause", body="the clause.", tags=("bank",)))
    thread = _thread(prose={"opening": "It ends on \\paperPull{bank}"})
    assert Composer(thread, {}).items(("opening",)) == "It ends on the clause."


def test_a_name_that_matches_nothing_fails_the_build(monkeypatch):
    _library(monkeypatch)
    with pytest.raises(ValueError, match="'typo'"):
        render({}, _thread(outline=(Heading("Title", ("typo",)),)))


# ─── The papers as written ───────────────────────────────────────────────────


@pytest.mark.parametrize("thread", THREADS.values(), ids=list(THREADS))
def test_every_name_a_paper_uses_resolves(thread):
    used = set(thread.names()) | {"abstract"}
    used |= {n for text in thread.prose.values() for n in SPLICE.findall(text)}
    for name in used - set(thread.prose):
        select(name, thread)
    unused = set(thread.prose) - used
    assert not unused, f"{thread.key} never prints its own {sorted(unused)}"


def test_a_name_means_one_thing():
    tags = {tag for f in FRAMING.values() for tag in f.tags}
    assert not tags & set(FRAMING)
    for thread in THREADS.values():
        assert not set(thread.prose) & (tags | set(FRAMING)), thread.key


def test_every_fragment_is_in_some_paper():
    pulled = {n for thread in THREADS.values() for n in thread.names()}
    prose = [text for thread in THREADS.values() for text in thread.prose.values()]
    prose += [f.body for f in FRAMING.values()]
    pulled |= {n for text in prose for n in SPLICE.findall(text)}
    orphans = {f.id for f in FRAMING.values() if not pulled & {f.id, *f.tags}}
    assert not orphans, f"no outline pulls: {sorted(orphans)}"


def test_no_fragment_gates_on_a_paper():
    """``requires`` is about the run. Which paper prints a fragment is its
    outline's business, so adding or renaming a paper is a change to one file."""
    for fragment in FRAMING.values():
        assert "thread" not in fragment.requires, fragment.id


def test_every_thesis_switch_is_argued_by_some_paper():
    main = (REPO_ROOT / "research" / "main.tex").read_text()
    declared = set(re.findall(r"\\newif\\if(paper\w+)", main))
    declared |= {thesis_switch(thesis) for thesis in theses()}
    for path in sorted(framing.FRAMING_DIR.parent.rglob("*.md")):
        unknown = set(re.findall(r"\\if(paper\w+)", path.read_text())) - declared
        assert not unknown, f"{path.name} switches on {sorted(unknown)}"


@pytest.mark.parametrize("key", THREADS)
def test_a_thesis_is_switched_on_only_where_it_is_argued(key):
    tex, _ = render({}, key)
    for thesis in theses():
        state = "true" if thesis in THREADS[key].argues else "false"
        assert f"\\{thesis_switch(thesis)}{state}" in tex


@pytest.mark.parametrize("key", THREADS)
def test_no_run_prints_a_figure_twice_or_a_dangling_section(key):
    """A second placement of a figure prints it twice under one label, and a
    reference to a section the run left out prints as question marks."""
    assert EXPERIMENTS
    for experiment in EXPERIMENTS:
        tex, summary = render(resolve_config(experiment), key)
        for macro in set(re.findall(r"\\paper[A-Za-z]+Figure(?![A-Za-z])", tex)):
            count = len(re.findall(re.escape(macro) + r"(?![A-Za-z])", tex))
            assert count == 1, f"{key}, {experiment}: {macro} placed {count} times"
        refs = set(re.findall(r"\\ref\{((?:sec|prf):[^}]+)\}", _argued(tex, key)))
        missing = refs - set(re.findall(r"\\label\{([^}]+)\}", tex))
        assert not missing, f"{key}, {experiment}: {sorted(missing)}"


def _argued(tex, key):
    """The rendered prose less the sentences arguing a thesis ``key`` does not."""
    for thesis in set(theses()) - set(THREADS[key].argues):
        switch = re.escape(f"\\if{thesis_switch(thesis)}")
        tex = re.sub(rf"(?s)(?<!newif){switch}(?![A-Za-z]).*?\\fi(?![A-Za-z])", "", tex)
    return tex
