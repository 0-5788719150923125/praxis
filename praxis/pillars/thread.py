"""Paper threads: one file per paper, holding everything that is the paper's own.

A thread is a document under ``praxis/pillars/threads/`` (format in
:mod:`praxis.pillars.prose`). Its front matter carries

- ``title`` / ``subtitle`` - the title block (research/title.tex)
- ``byline``               - the author line, in place of the run's author list
- ``outline``              - the sections, in order, and what each one pulls in
- ``appendix``             - the same, after ``\\appendix``
- ``closing``              - the same, after the references
- ``argues``               - the theses it defends (see below)
- ``pillars``              - which content generators (build.py STEPS) run

and its body holds the prose only this paper has, each piece under a ``# name``
line. ``# abstract`` fills the abstract.

An outline is a list. An entry is either a heading with a list of its own::

    - title: What Survives
      label: survives              # optional; becomes \\label{sec:survives}
      pull: [survives, one-registry, {title: Depth as a loop, pull: [loop]}]

or the name of some prose, looked up in this order: a piece of the thread's own,
one fragment of :mod:`praxis.pillars.framing` by its id, every fragment carrying
that tag. Use a fragment's id where the order of the argument matters, and a tag
where a fragment written later belongs too. A heading whose prose is all absent
from the run being reported is left out, a passage prints once, where it is
first pulled, and a name that matches nothing fails the build.

``argues`` switches on the sentences, inside passages that several papers share,
that only make sense to a paper defending that thesis: ``harmonic-thesis`` sets
``\\ifpaperHarmonicThesis``.

Nothing outside this directory names a thread, so a new paper is a new file here
plus whatever prose it needs. ``--title`` selects one, by file name.
"""

import glob
import os
from dataclasses import dataclass, field
from typing import Dict, Iterator, Tuple, Union

from praxis import registry
from praxis.pillars.geometries import RESEARCH_DIR
from praxis.pillars.prose import entries, paragraphs, read_document
from praxis.registry import Entry

THREADS_DIR = os.path.join(os.path.dirname(__file__), "threads")
TITLE_TEX = os.path.join(RESEARCH_DIR, "title.tex")

DEFAULT_THREAD = "acceptance"


@dataclass(frozen=True)
class Heading:
    """A titled stretch of the outline. Its depth is how far in it sits."""

    title: str
    pull: Tuple["Item", ...]
    label: str = ""


# A heading, or the name of some prose.
Item = Union[Heading, str]


@dataclass(frozen=True)
class Thread:
    key: str
    title: str
    subtitle: str
    pillars: Tuple[str, ...]  # step keys from praxis.pillars.build.STEPS
    outline: Tuple[Item, ...] = ()
    appendix: Tuple[Item, ...] = ()
    closing: Tuple[Item, ...] = ()
    argues: Tuple[str, ...] = ()
    byline: str = ""
    prose: Dict[str, str] = field(default_factory=dict)

    def names(self) -> Iterator[str]:
        """Every name the outline, appendix and closing pull, in order."""
        stack = [*self.closing[::-1], *self.appendix[::-1], *self.outline[::-1]]
        while stack:
            item = stack.pop()
            if isinstance(item, Heading):
                stack.extend(item.pull[::-1])
            else:
                yield item


def _items(raw, source: str) -> Tuple[Item, ...]:
    """An outline list from front matter, checked for shape."""
    items = []
    for entry in raw or []:
        if isinstance(entry, str):
            items.append(entry)
        elif isinstance(entry, dict) and {"title", "pull"} <= set(entry) <= {
            "title",
            "label",
            "pull",
        }:
            items.append(
                Heading(
                    title=str(entry["title"]),
                    label=str(entry.get("label", "")),
                    pull=_items(entry["pull"], source),
                )
            )
        else:
            raise ValueError(
                f"{source}: an outline entry is a name, or a mapping of title, "
                f"pull and an optional label; got {entry!r}"
            )
    return tuple(items)


def _discover() -> dict:
    threads = {}
    for path in sorted(glob.glob(os.path.join(THREADS_DIR, "*.md"))):
        source = os.path.basename(path)
        key = os.path.splitext(source)[0]
        meta, body = read_document(path)
        threads[key] = Thread(
            key=key,
            title=str(meta.get("title", key)),
            subtitle=str(meta.get("subtitle", "")),
            pillars=tuple(meta.get("pillars", [])),
            outline=_items(meta.get("outline"), source),
            appendix=_items(meta.get("appendix"), source),
            closing=_items(meta.get("closing"), source),
            argues=tuple(meta.get("argues", [])),
            byline=str(meta.get("byline", "")),
            prose={name: paragraphs(text) for name, text in entries(body).items()},
        )
    return threads


registry.declare(
    "threads",
    {
        key: Entry(thread, ": ".join(filter(None, (thread.title, thread.subtitle))))
        for key, thread in _discover().items()
    },
    title="Paper threads",
    doc=(
        (
            "Layouts of the living paper, one per document under "
            "``praxis/pillars/threads/``: the title block, the outline that says "
            "which prose goes where, the prose only that paper has, and which content "
            f"generators run. Unset builds ``{DEFAULT_THREAD}``."
        )
    ),
)


def resolve_thread(name=None) -> Thread:
    """Map a --title key (or None) to its Thread."""
    key = name or DEFAULT_THREAD
    if isinstance(key, Thread):
        return key
    if key not in registry.namespace("threads"):
        raise KeyError(
            f"Unknown thread {key!r}. Known: {sorted(registry.namespace("threads"))}"
        )
    return registry.lookup("threads", key)


def write_title(thread: Thread) -> dict:
    """Write the selected thread's title block into research/."""
    with open(TITLE_TEX, "w") as fh:
        fh.write("% Generated by praxis/pillars/thread.py - do not edit by hand.\n")
        fh.write("\\newcommand{\\paperTitle}{" + thread.title + "}\n")
        fh.write("\\newcommand{\\paperSubtitle}{" + thread.subtitle + "}\n")
    return {"thread": thread.key}
