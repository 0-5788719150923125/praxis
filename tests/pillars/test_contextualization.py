"""The run's line in the mean_of_meanings figure."""

from praxis.pillars import contextualization


def test_a_reading_draws_the_run_and_no_reading_draws_nothing(tmp_path, monkeypatch):
    out = tmp_path / "contextualization.tex"
    monkeypatch.setattr(contextualization, "OUT_TEX", str(out))
    reading = {
        "step": 4096,
        "depths": [
            {"index": 0.2, "separation": 0.55, "retrieval": 0.40},
            {"index": 0.4, "separation": 0.60, "retrieval": 0.45},
            {"index": None, "separation": None, "retrieval": None},
        ],
    }
    summary = contextualization.export_contextualization(reading)
    assert summary == {"rendered": True, "depths": 2, "step": 4096}
    tex = out.read_text()
    assert "\\newcommand{\\paperContextRunPlot}" in tex
    assert "(0.200,0.400) (0.400,0.450)" in tex and "step 4,096" in tex

    assert contextualization.export_contextualization({"depths": []}) == {
        "rendered": False
    }
    assert not out.exists()
