"""Rescore the paper's released programs (results/programs/) and compare with results/runs.csv.

    biowsp reproduce               all 74 tasks (needs the prepared data of each)
    biowsp reproduce NUC-01 CLN-07
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
TOL = 1e-9


def main(names: list[str]) -> int:
    from biowsp.data import NOT_HOSTED
    from biowsp.harness.score import score_file
    from biowsp.tasks import TASKS, get

    tasks = [get(n) for n in names] if names else list(TASKS.values())
    rows = defaultdict(list)
    for r in csv.DictReader(open(RESULTS / "runs.csv")):
        rows[r["task"]].append(r)
    bad = 0
    for task in tasks:
        if not (task.dir / "test.npz").exists():
            print(f"{task.id}: no data (biowsp {'prepare' if task.id in NOT_HOSTED else 'download'} {task.id})")
            bad += 1
            continue
        cells, worst = defaultdict(list), 0.0
        for r in rows[task.id]:
            program = RESULTS / "programs" / task.id / f"{r['agent']}_n{r['budget']}_r{r['run']}" / "weights.py"
            got = score_file(task, program)
            worst = max(worst, abs(got["test"][task.primary] - float(r["test"])),
                        abs(got["dev"][task.primary] - float(r["dev"])))
            cells[(r["agent"], r["budget"])].append(got["test"][task.primary])
        means = "  ".join(f"{a} N={n}: {sum(v) / len(v):.4f}" for (a, n), v in sorted(cells.items()))
        ok = worst <= TOL
        bad += not ok
        print(f"{task.id} {task.primary}  {means}  {'reproduced' if ok else f'DIFFERS (max {worst:.2e})'}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
