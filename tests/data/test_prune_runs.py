"""--keep: RunManager.prune_runs deletes all but the N most recently active runs."""

import json
import os

import pytest

from praxis.data.runs import RunManager


def _make_run(manager, name, mtime, preserve=False):
    run = manager.runs_dir / name
    (run / "model").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"preserve": preserve}))
    ckpt = run / "model" / "last.ckpt"
    ckpt.write_text("x")
    for path in (ckpt, run / "model", run / "config.json", run):
        os.utime(path, (mtime, mtime))
    return run


def test_keeps_the_most_recently_active(tmp_path):
    manager = RunManager(str(tmp_path))
    for i, name in enumerate(["a", "b", "c", "d"]):
        _make_run(manager, name, mtime=1000 + i)

    deleted = manager.prune_runs(2, current="d")

    assert sorted(deleted) == ["a", "b"]
    assert sorted(p.name for p in manager.runs_dir.iterdir()) == ["c", "d"]


def test_current_run_survives_even_when_oldest(tmp_path):
    manager = RunManager(str(tmp_path))
    _make_run(manager, "old", mtime=1000)
    _make_run(manager, "new", mtime=2000)

    manager.prune_runs(1, current="old")

    assert [p.name for p in manager.runs_dir.iterdir()] == ["old"]


def test_activity_inside_the_run_counts(tmp_path):
    """A run launched long ago but still writing ranks as recent."""
    manager = RunManager(str(tmp_path))
    live = _make_run(manager, "live", mtime=1000)
    _make_run(manager, "idle", mtime=2000)
    _make_run(manager, "current", mtime=3000)
    os.utime(live / "model" / "last.ckpt", (4000, 4000))

    manager.prune_runs(2, current="current")

    assert sorted(p.name for p in manager.runs_dir.iterdir()) == ["current", "live"]


def test_preserved_runs_are_kept_and_not_counted(tmp_path):
    manager = RunManager(str(tmp_path))
    _make_run(manager, "pinned", mtime=1000, preserve=True)
    _make_run(manager, "a", mtime=2000)
    _make_run(manager, "b", mtime=3000)

    deleted = manager.prune_runs(1, current="b")

    assert deleted == ["a"]
    assert sorted(p.name for p in manager.runs_dir.iterdir()) == ["b", "pinned"]


def test_rejects_zero(tmp_path):
    with pytest.raises(ValueError):
        RunManager(str(tmp_path)).prune_runs(0)
