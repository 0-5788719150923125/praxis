"""The framework census: registry, flags and conditional prose, counted."""

from praxis import registry
from praxis.pillars import census


def test_every_namespace_is_counted():
    counts = dict(census.registry_counts())
    assert set(counts) == {ns.name for ns in registry.namespaces()}
    assert counts["threads"] == len(registry.namespace("threads"))


def test_the_table_lists_every_namespace_once():
    counts = census.registry_counts()
    table = census.table_tex(counts)
    for name, size in counts:
        cell = f"\\texttt{{{name.replace('_', chr(92) + '_')}}} & {size}"
        assert table.count(cell) == 1, name


def test_prose_counts_nest():
    counts = census.prose_counts("beta", "blind_watchmaking")
    assert 0 < counts["rendered"] <= counts["fragments"]
    assert 0 < counts["gated"] <= counts["fragments"]
    assert counts["inlines"] > 0


def test_export_writes_every_macro(tmp_path, monkeypatch):
    monkeypatch.setattr(census, "OUT_TEX", str(tmp_path / "census.tex"))
    summary = census.export_census("beta", None)
    tex = (tmp_path / "census.tex").read_text()
    for macro in (
        "paperCensusNamespaces",
        "paperCensusProfiles",
        "paperCensusFlags",
        "paperCensusFragments",
        "paperCensusGated",
        "paperCensusRendered",
        "paperCensusInlines",
        "paperCensusTable",
    ):
        assert f"\\newcommand{{\\{macro}}}" in tex, macro
    assert summary["profiles"] == sum(size for _, size in census.registry_counts())
