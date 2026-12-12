"""Create the agent workspace of one run.

The workspace RUNS/<RUN-ID>/ holds what the agent may see: TASK.md (the task card), classes.txt, features.txt
(feature-vector tasks), a stub weights.py and three command wrappers -- check.py, run.py and eval_dev.py (the last
only with a dev budget). The wrappers exec the harness evaluator; the data, the evaluator and the run state in
STATE/<RUN-ID>/ stay outside the workspace.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from biowsp import config

EVALUATOR = Path(__file__).resolve().with_name("evaluator.py")
WRAPPER = '''#!/usr/bin/env python3
"""{doc}"""
import os
import sys

os.execv({py!r}, [{py!r}, "-I", "-B", {evaluator!r}, {cmd!r}, {state!r}] + sys.argv[1:2])
'''
STUB = '''import numpy as np


def build(features, classes):
    """Return the model's weights (see TASK.md). This stub predicts the first class for every input."""
    raise NotImplementedError("write your model here")
'''
COMMANDS = {"check.py": ("check", "Free: build weights.py in the sandbox and check it on synthetic inputs."),
            "run.py": ("run", "Free: python3 run.py FILE.py runs your own FILE.py in the sandbox (no data)."),
            "eval_dev.py": ("eval", "Score weights.py on the dev set (at most {budget} times in total).")}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_id(task_id: str, budget: int, agent: str | None, tag: str) -> str:
    return "_".join([task_id] + ([agent] if agent else []) + [f"n{budget}", tag])


def load_config(state: Path) -> dict:
    return json.loads((Path(state) / "config.json").read_text())


def create(task, budget: int, agent: str | None = None, tag: str = "r1") -> str:
    """Make the workspace and the state folder of a new run; return its run id."""
    rid = run_id(task.id, budget, agent, tag)
    run_dir, state = config.RUNS / rid, config.STATE / rid
    if run_dir.exists() or state.exists():
        raise SystemExit(f"run {rid} exists already ({run_dir})")
    card = task.card(budget)
    classes, features = task.classes, task.features()
    run_dir.mkdir(parents=True)
    (state / "snapshots").mkdir(parents=True)
    (run_dir / "TASK.md").write_text(card)
    (run_dir / "classes.txt").write_text("\n".join(classes) + "\n")
    if features is not None:
        (run_dir / "features.txt").write_text("\n".join(features) + "\n")
    (run_dir / "weights.py").write_text(STUB)
    wrappers = {}
    for name, (cmd, doc) in COMMANDS.items():
        if cmd == "eval" and budget <= 0:
            continue
        path = run_dir / name
        path.write_text(WRAPPER.format(doc=doc.format(budget=budget), py=sys.executable, evaluator=str(EVALUATOR),
                                       cmd=cmd, state=str(state)))
        os.chmod(path, 0o444)
        wrappers[name] = sha256_file(path)
    cfg = {"run_id": rid, "task": task.id, "budget": budget, "agent": agent, "run_dir": str(run_dir),
           "data": str(config.DATA), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "wrappers": wrappers,
           "card_sha256": hashlib.sha256(card.encode()).hexdigest()}
    (state / "config.json").write_text(json.dumps(cfg, indent=1))
    return rid
