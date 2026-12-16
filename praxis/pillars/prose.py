"""Prose documents: the paper's stored text, as a file a person can just type.

A document is a ``.md`` file in two parts. The first is front matter, YAML
between two ``---`` lines, for what the code reads (its tags, what the
run must have built, a paper's outline). Everything after it is the prose, in
LaTeX, with no indentation and no quoting::

    ---
    # Notes for whoever edits the file go here, as YAML comments.
    tags: [loop]
    requires: {halting_type: equilibrium}
    ---

    Wrap lines wherever you like. A blank line starts a new paragraph.

A document that carries more than one piece of prose (a thread's abstract and
introduction, a proof's statement and argument) names each with a line
``# name``, and the piece runs to the next such line::

    # statement

    For $a,b \\in \\{0,1\\}$ ...

    # proof

    ...

The prose is joined to one line per paragraph before it reaches TeX, so a
``%`` comment inside a paragraph would swallow the rest of it; keep notes in
the front matter.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

import yaml

FENCE = "---"
_ENTRY = re.compile(r"^# (\S+)\s*$")


def read_document(path: Path) -> Tuple[Dict, str]:
    """A document's front matter (as a dict) and the text after it."""
    lines = Path(path).read_text().split("\n")
    if lines[0].strip() != FENCE:
        raise ValueError(f"{Path(path).name}: must open with a '{FENCE}' line")
    for end in range(1, len(lines)):
        if lines[end].strip() == FENCE:
            break
    else:
        raise ValueError(f"{Path(path).name}: front matter is never closed")
    meta = yaml.safe_load("\n".join(lines[1:end])) or {}
    # Markdown formatters escape a bare * on save; the bodies are LaTeX, where
    # an escaped \* breaks pgfplots expressions such as {0.19*x}.
    return meta, "\n".join(lines[end + 1 :]).replace("\\*", "*")


def entries(text: str) -> Dict[str, str]:
    """The named pieces of a document's prose, in the order written. Text before
    the first ``# name`` line belongs to no piece and is dropped."""
    found: Dict[str, list] = {}
    current = None
    for line in text.split("\n"):
        match = _ENTRY.match(line)
        if match:
            current = found.setdefault(match.group(1), [])
        elif current is not None:
            current.append(line)
    return {name: "\n".join(lines).strip() for name, lines in found.items()}


def paragraphs(text: str) -> str:
    """Freely wrapped prose as TeX paragraphs: each paragraph on one line, a
    blank line between them."""
    blocks = re.split(r"\n\s*\n", (text or "").strip())
    joined = (" ".join(line.strip() for line in block.split("\n")) for block in blocks)
    return "\n\n".join(block for block in joined if block)
