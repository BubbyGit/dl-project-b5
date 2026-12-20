import csv
import json
from shutil import copyfile

import pytest

import start
from flipbench.config import load_experiment
from flipbench.envinfo import REPO_ROOT
from flipbench.report import check, report
from flipbench.sweep import read_jsonl, run_key

folder = REPO_ROOT / "results" / "final"


@pytest.fixture
def logs():
    runs = read_jsonl(folder / "runs.jsonl")
    sessions = read_jsonl(folder / "sessions.jsonl")
    return runs, {s["session"]: s for s in sessions}


def test_plan(logs):
    runs, sessions = logs
    check(runs, sessions)
    a, b = [{s.key() for s in load_experiment(REPO_ROOT / "configs" / name).runs()}
            for name in ("table6.yaml", "translate.yaml")]
    groups, names = start.plan()
    assert (len(a), len(b), len(a & b), len(a | b)) == (300, 450, 150, 600)
    assert a | b == set(names) == {run_key(r) for r in runs}
    assert len(groups) == 200
    cards = {run_key(r): r["gpu"] for r in runs}
    for group in groups:
        assert len({(s.epochs, s.seed, s.translate, cards[s.key()]) for s in group}) == 1
        assert {s.flip for s in group} == {"none", "random", "alternating"}


def test_resume(logs, tmp_path, monkeypatch):
    runs, _ = logs
    groups, _ = start.plan()
    monkeypatch.setattr(start, "out", tmp_path)
    p = tmp_path / "run-000-0.json"
    p.write_text(json.dumps(runs[0]))
    assert start.save(groups) == 1
    assert read_jsonl(tmp_path / "runs.jsonl") == [runs[0]]
    p.write_text(json.dumps(runs[1]))
    with pytest.raises(ValueError):
        start.save(groups)


def test_missing_or_duplicate(logs):
    runs, sessions = logs
    with pytest.raises(ValueError, match="missing"):
        check(runs[:-1], sessions)
    with pytest.raises(ValueError, match="duplicate"):
        check(runs + [runs[0]], sessions)


@pytest.mark.parametrize("key, value", [("steps", 481), ("session", "unknown"), ("val_acc", 1.1),
                                        ("tta_val_acc", float("nan")), ("train_time_s", float("inf"))])
def test_invalid_run(logs, key, value):
    runs, sessions = logs
    runs[0][key] = value
    with pytest.raises(ValueError):
        check(runs, sessions)


def test_history(logs):
    runs, sessions = logs
    runs[0]["history"][2]["train_loss"] = float("nan")
    with pytest.raises(ValueError, match="history"):
        check(runs, sessions)


def test_report(tmp_path):
    for name in ("runs.jsonl", "sessions.jsonl"):
        copyfile(folder / name, tmp_path / name)
    report(tmp_path)
    for name, count in (("table6", 12), ("paired", 24), ("translate", 6), ("time", 4)):
        with (tmp_path / "tables" / f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == count
        if name == "translate":
            row = next(r for r in rows if r["translate"] == "4" and r["tta"] == "0")
            assert float(row["posthoc_gain_vs_t2_pp"]) == pytest.approx(0.0148)
            assert float(row["change_ci95_low_pp"]) < 0 < float(row["change_ci95_high_pp"])
    for name in ("accuracy", "effect", "table6", "translate", "history"):
        for ext in ("png", "svg"):
            assert (tmp_path / "figures" / f"{name}.{ext}").stat().st_size > 0
