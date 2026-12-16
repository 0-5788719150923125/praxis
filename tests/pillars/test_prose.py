"""Prose documents: front matter, named entries, and paragraph joining."""

import pytest

from praxis.pillars.prose import entries, paragraphs, read_document


def test_front_matter_and_body_are_split(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text("---\n# a note\nsection: harmonic\norder: 20\n---\n\nOne line\nwrapped.\n")
    meta, body = read_document(path)
    assert meta == {"section": "harmonic", "order": 20}
    assert paragraphs(body) == "One line wrapped."


def test_a_document_without_front_matter_is_refused(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text("Just prose.\n")
    with pytest.raises(ValueError, match="must open with"):
        read_document(path)
    path.write_text("---\nsection: harmonic\n\nNever closed.\n")
    with pytest.raises(ValueError, match="never closed"):
        read_document(path)


def test_entries_run_to_the_next_heading():
    text = "a note, dropped\n\n# statement\n\nA claim.\n\n# proof\n\nStep one.\n\nStep two.\n"
    assert entries(text) == {"statement": "A claim.", "proof": "Step one.\n\nStep two."}


def test_latex_is_passed_through_untouched():
    text = "# theory\n\n\\section{Title}\n\nIt's $x_1 \\in \\{0,1\\}$ - a 75\\% share #1.\n"
    assert entries(text)["theory"] == "\\section{Title}\n\nIt's $x_1 \\in \\{0,1\\}$ - a 75\\% share #1."


def test_paragraphs_join_wrapped_lines_and_keep_breaks():
    assert paragraphs("one\n  two\n\n\n\nthree\nfour\n") == "one two\n\nthree four"
    assert paragraphs("") == ""


def test_a_formatter_escaped_asterisk_reads_bare(tmp_path):
    path = tmp_path / "doc.md"
    path.write_text("---\ntitle: t\n---\n\n# body\n\n\\addplot {0.19\\*x};\n")
    _, body = read_document(path)
    assert "{0.19*x}" in body
