"""The retraction thread's records: the ledger of failures and the commit hours."""

import math
import re

from praxis.pillars import failures, interference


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


def test_the_hours_survive_a_checkout_with_no_history(tmp_path, monkeypatch):
    monkeypatch.setattr(interference, "OUT_TEX", str(tmp_path / "interference.tex"))
    monkeypatch.setattr(interference, "commit_times", lambda: [])
    assert not interference.export_interference()
