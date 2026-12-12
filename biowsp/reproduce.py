"""Rescore the paper's released programs (results/programs/) and compare with results/runs.csv.

    biowsp reproduce               all 74 tasks (needs the prepared data of each)
    biowsp reproduce NUC-01 CLN-07
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
TOL = 1e-9


def main(names: list[str]) -> int:
    from biowsp.data import NOT_HOSTED
    from biowsp.harness.score import score_file
    from biowsp.tasks import TASKS, get

    tasks = [get(n) for n in names] if names else list(TASKS.values())
    rows = defaultdict(list)
    if not (RESULTS / "runs.csv").is_file():
        raise SystemExit("Missing results/runs.csv. Install from the repository with 'python -m pip install -e .'.")
    with (RESULTS / "runs.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            rows[r["task"]].append(r)
    expected = sorted(product(("claude", "codex"), ("0", "10"), ("1", "2", "3")))
    bad = 0
    for task in tasks:
        if sorted((r["agent"], r["budget"], r["run"]) for r in rows[task.id]) != expected:
            raise SystemExit(f"{task.id}: expected 12 distinct runs in results/runs.csv")
        if not (task.dir / "test.npz").exists():
            print(f"{task.id}: no data (biowsp {'prepare' if task.id in NOT_HOSTED else 'download'} {task.id})")
            bad += 1
            continue
        cells, worst = defaultdict(list), 0.0
        for r in rows[task.id]:
            program = RESULTS / "programs" / task.id / f"{r['agent']}_n{r['budget']}_r{r['run']}" / "weights.py"
            got = score_file(task, program)
            for split in ("test", "dev"):
                diff = abs(got[split][task.primary] - float(r[split]))
                if not math.isfinite(diff):
                    raise SystemExit(f"{task.id} {program.parent.name}: non-finite {split} score")
                worst = max(worst, diff)
            cells[(r["agent"], r["budget"])].append(got["test"][task.primary])
        means = "  ".join(f"{a} N={n}: {sum(v) / len(v):.4f}" for (a, n), v in sorted(cells.items()))
        ok = worst <= TOL
        bad += not ok
        print(f"{task.id} {task.primary}  {means}  {'reproduced' if ok else f'DIFFERS (max {worst:.2e})'}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
