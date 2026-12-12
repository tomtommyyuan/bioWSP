"""The task registry: 74 tasks in 24 domains, each with a card that renders to the published bytes."""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import pytest

from biowsp import metrics
from biowsp.data import CHECKSUMS
from biowsp.tasks import DOMAINS, TASKS, get

ROOT = Path(__file__).resolve().parents[1]


def test_74_tasks_in_24_domains():
    assert len(TASKS) == 74
    assert {t.domain for t in TASKS.values()} == set(DOMAINS) and len(DOMAINS) == 24
    order = [r["task"] for r in csv.DictReader(open(ROOT / "results" / "tasks.csv"))]
    assert list(TASKS) == order


@pytest.mark.parametrize("tid", list(TASKS))
def test_task_definition(tid):
    t = TASKS[tid]
    assert get(t.slug) is t and t.title and t.classes
    metrics.higher_is_better(t.primary)
    for budget in ("0", "10"):
        card = t.card(int(budget))
        assert "{{" not in card and hashlib.sha256(card.encode()).hexdigest() == CHECKSUMS[tid]["cards"][budget]
    assert "eval_dev.py" in t.card(10) and "There is no feedback" in t.card(0)


def test_released_programs_are_complete():
    with (ROOT / "results" / "runs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = set(product(TASKS, ("claude", "codex"), ("0", "10"), ("1", "2", "3")))
    assert len(rows) == len(expected) == 888
    assert {(r["task"], r["agent"], r["budget"], r["run"]) for r in rows} == expected
    for r in rows:
        d = ROOT / "results" / "programs" / r["task"] / f"{r['agent']}_n{r['budget']}_r{r['run']}"
        assert (d / "weights.py").is_file() and (d / "FINAL.md").is_file()


def test_published_means_and_expert_rule_comparisons():
    """Check the released scores against the task summaries and the expert-rule row of Table 1."""
    scores = defaultdict(list)
    with (ROOT / "results" / "runs.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            assert r["metric"] == TASKS[r["task"]].primary
            scores[r["task"], f"{r['agent']}_n{r['budget']}"].append(float(r["test"]))
    with (ROOT / "results" / "tasks.csv").open(newline="") as f:
        tasks = list(csv.DictReader(f))
    assert sum(bool(t["rule_score"]) for t in tasks) == 49
    for column, expected in {"claude_n0": 41, "claude_n10": 48, "codex_n0": 45, "codex_n10": 47}.items():
        wins = 0
        for t in tasks:
            score = mean(scores[t["task"], column])
            assert f"{score:.4f}" == t[column], (t["task"], column)
            if t["rule_score"]:
                rule = float(t["rule_score"])
                wins += score > rule if metrics.higher_is_better(t["metric"]) else score < rule
        assert wins == expected, column
