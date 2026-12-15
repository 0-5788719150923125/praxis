"""The retraction thread's records: claims withdrawn, failures, hours, runs."""

import math
import re

from praxis.pillars import attrition, failures, interference, retractions
from praxis.pillars.conjectures import CONJECTURES
from praxis.pillars.retractions import RETRACTIONS, render, strike


def test_a_struck_claim_keeps_every_word():
    for claim in CONJECTURES.values():
        struck = strike(claim.claim)
        bare = struck.replace("\\paperStrikeSpace ", " ").replace("\\allowbreak ", "")
        bare = re.sub(r"\\paperStrike\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", bare)
        assert bare.split() == claim.claim.split(), claim.id


def test_a_conjecture_without_a_retraction_stands():
    kept = {k: v for k, v in RETRACTIONS.items() if k != "always-grokking"}
    tex = render(CONJECTURES, kept)
    assert tex.count("\\textit{Standing.}") == 1
    assert tex.count("\\textbf{Retracted:") == len(kept)


def test_the_ledger_counts_and_orders_its_failures():
    tex = failures.render(failures.FAILURES)
    assert f"{{\\paperFailureCount}}{{{len(failures.FAILURES)}}}" in tex
    dates = re.findall(r"\\footnotesize (\d{4}-\d{2}-\d{2});", tex)
    assert len(dates) == len(failures.FAILURES)
    assert dates == sorted(dates)


def test_the_daily_mode_recovers_a_planted_peak():
    counts = [10 + 4 * math.cos(2 * math.pi * (t - 22) / 24) for t in range(24)]
    amplitude, peak, share = interference.daily_mode(counts)
    assert math.isclose(amplitude, 4) and math.isclose(peak, 22)
    assert math.isclose(share, 1)


def test_exports_survive_a_machine_with_no_history(tmp_path, monkeypatch):
    monkeypatch.setattr(attrition, "OUT_TEX", str(tmp_path / "attrition.tex"))
    monkeypatch.setattr(interference, "OUT_TEX", str(tmp_path / "interference.tex"))
    monkeypatch.setattr(attrition, "run_lengths", lambda: [])
    monkeypatch.setattr(interference, "commit_times", lambda: [])
    attrition.export_attrition()
    interference.export_interference()
    assert "paperSurvivalRuns" not in (tmp_path / "attrition.tex").read_text()
