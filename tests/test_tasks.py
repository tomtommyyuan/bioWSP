"""The task registry: 74 tasks in 24 domains, each with a card that renders to the published bytes."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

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
    rows = list(csv.DictReader(open(ROOT / "results" / "runs.csv")))
    assert len(rows) == 888
    for r in rows:
        d = ROOT / "results" / "programs" / r["task"] / f"{r['agent']}_n{r['budget']}_r{r['run']}"
        assert (d / "weights.py").is_file() and (d / "FINAL.md").is_file()
