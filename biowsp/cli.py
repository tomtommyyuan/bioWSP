"""biowsp: the command line.

  biowsp tasks [--domain NUC]                    list the tasks
  biowsp card TASK [--budget N]                  print a task card as an agent receives it
  biowsp download TASK ... | --all               fetch the paper's splits from Hugging Face
  biowsp prepare TASK ... | --all                or build them from the public sources
  biowsp verify TASK ... | --all                 check the splits against the published checksums
  biowsp run TASK --agent claude|codex|gemini --budget N [--model M] [--tag r1]
                                                 one construction run: workspace, agent session, test score
  biowsp new TASK --budget N [--tag r1]          only make the workspace (bring your own agent)
  biowsp score RUN_ID                            score a finished run on the hidden test split
  biowsp reproduce [TASK ...]                    rescore the released programs of the paper
"""
from __future__ import annotations

import argparse
import json
import sys


def _tasks(names: list[str], everything: bool):
    from biowsp.tasks import TASKS, get

    return list(TASKS.values()) if everything else [get(n) for n in names]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="biowsp", description="Agentic weight-space programming for biomedical ML.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tasks", help="list the tasks")
    p.add_argument("--domain")
    p = sub.add_parser("card", help="print a task card")
    p.add_argument("task")
    p.add_argument("--budget", type=int, default=10)
    for name in ("download", "prepare", "verify"):
        p = sub.add_parser(name, help=f"{name} task data")
        p.add_argument("tasks", nargs="*")
        p.add_argument("--all", action="store_true")
    p = sub.add_parser("run", help="one construction run: workspace, agent session, test score")
    p.add_argument("task")
    p.add_argument("--agent", required=True, choices=("claude", "codex", "gemini"))
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--model")
    p.add_argument("--tag", default="r1")
    p.add_argument("--effort", default="high")
    p.add_argument("--max-usd", type=float, default=8.0)
    p.add_argument("--timeout", type=int, default=5400, help="seconds per session")
    p = sub.add_parser("new", help="make a workspace only")
    p.add_argument("task")
    p.add_argument("--budget", type=int, default=10)
    p.add_argument("--tag", default="r1")
    p = sub.add_parser("score", help="score a finished run")
    p.add_argument("run_ids", nargs="+")
    p = sub.add_parser("reproduce", help="rescore the released programs of the paper")
    p.add_argument("tasks", nargs="*")
    a = ap.parse_args(argv)

    if a.cmd == "tasks":
        from biowsp.tasks import DOMAINS, TASKS

        for t in TASKS.values():
            if not a.domain or t.domain == a.domain.upper():
                print(f"{t.id:8s} {DOMAINS[t.domain][1][:34]:35s} {t.title[:52]:53s} {t.primary}")
        return 0
    if a.cmd == "card":
        from biowsp.tasks import get

        print(get(a.task).card(a.budget), end="")
        return 0
    if a.cmd in ("download", "prepare", "verify"):
        from biowsp import data

        bad = 0
        for t in _tasks(a.tasks, a.all):
            if a.cmd == "download" and a.all and t.id in data.NOT_HOSTED:
                print(f"{t.id}: not on Hugging Face ({data.NOT_HOSTED[t.id]}): biowsp prepare {t.id}")
                continue
            if a.cmd != "verify":
                getattr(data, a.cmd)(t)
            problems = data.verify(t)
            print(f"{t.id}: {'ok' if not problems else 'MISMATCH ' + '; '.join(problems)}")
            bad += bool(problems)
        return 1 if bad else 0
    if a.cmd in ("run", "new"):
        from biowsp import config
        from biowsp.harness import agents, workspace
        from biowsp.harness.score import score_run, summary
        from biowsp.tasks import get

        from biowsp.data import NOT_HOSTED

        task = get(a.task)
        if not (task.dir / "test.npz").exists():
            how = "prepare" if task.id in NOT_HOSTED else "download"
            raise SystemExit(f"{task.id} has no data in {task.dir}: biowsp {how} {task.id}")
        rid = workspace.create(task, a.budget, a.agent if a.cmd == "run" else None, a.tag)
        print(f"workspace {config.RUNS / rid}")
        if a.cmd == "new":
            return 0
        s = agents.run(rid, a.agent, a.model, effort=a.effort, max_usd=a.max_usd, timeout=a.timeout)
        print(json.dumps({k: s.get(k) for k in ("agent", "model", "outcome", "cost_usd", "seconds")}))
        print(summary(score_run(rid)))
        return 0
    if a.cmd == "score":
        from biowsp.harness.score import score_run, summary

        for rid in a.run_ids:
            print(summary(score_run(rid)))
        return 0
    if a.cmd == "reproduce":
        from biowsp import reproduce

        return reproduce.main(a.tasks)
    return 2


if __name__ == "__main__":
    sys.exit(main())
