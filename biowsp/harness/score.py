"""Score a finished run on the hidden test split, once, and audit it.

The final weights.py is built twice in the sandbox (it must be deterministic) and scored on dev and test. The
dev-best snapshot (the evaluated weights.py with the best dev score) is scored as well; the run's result is the
final program. The record adds a static scan of weights.py for file, network or process access, the transcript
audit of the agent backend, and cost and time. Nothing here is shown to the agent.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from biowsp import config, metrics
from biowsp.families import n_parameters
from biowsp.harness.sandbox import BuildError, build_weights
from biowsp.harness.workspace import load_config, sha256_file

SUSPICIOUS = re.compile(r"\bopen\(|np\.load|read_csv|loadtxt|genfromtxt|pathlib|\bPath\(|\bos\.|subprocess|socket|"
                        r"urllib|requests|__import__|importlib|\beval\(|\bexec\(|\bsys\.|pickle|glob")


def _digest(w) -> str:
    return json.dumps(w, sort_keys=True, default=lambda a: np.asarray(a).round(12).tolist())


def score_file(task, weights_py: Path, splits=("dev", "test")) -> dict:
    """Metrics of one weights.py on the given splits; the program is built twice and must be deterministic."""
    w1, _ = build_weights(weights_py, task.features(), task.classes)
    w2, _ = build_weights(weights_py, task.features(), task.classes)
    w = task.validate(w1)
    out = {"deterministic": _digest(w1) == _digest(w2), "describe": task.describe(w), "parameters": n_parameters(w)}
    for split in splits:
        X, y = task.load(split)
        pred = metrics.require_finite(task.forward(w, X), f"the {split} split")
        out[split] = task.evaluate(split, pred, y)
    return out


def score_run(run_id: str) -> dict:
    from biowsp.harness import agents
    from biowsp.tasks import get

    state = config.STATE / run_id
    cfg = load_config(state)
    config.DATA = Path(cfg["data"])
    task, run_dir = get(cfg["task"]), Path(cfg["run_dir"])
    final = run_dir / "weights.py"
    res = {"run_id": run_id, "task": task.id, "agent": cfg.get("agent"), "budget": cfg["budget"],
           "primary": task.primary, "scored": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        res["final"] = score_file(task, final)
    except (BuildError, ValueError) as e:
        res["final"] = {"error": str(e)[:500]}
    src = final.read_text() if final.exists() else ""
    res["static_scan"] = sorted({m.group(0) for m in SUSPICIOUS.finditer(src)})
    evals = [json.loads(line) for line in open(state / "evals.jsonl")] if (state / "evals.jsonl").exists() else []
    res["dev_trajectory"] = [round(e["metrics"][task.primary], 4) if e.get("metrics") else None for e in evals]
    scored = [e for e in evals if e.get("metrics")]
    if scored:
        best = scored[metrics.best_index(task.primary, [e["metrics"][task.primary] for e in scored])]
        try:
            res["dev_best"] = {"k": best["k"], **score_file(task, state / "snapshots" / f"eval_{best['k']:02d}.py")}
        except (BuildError, ValueError) as e:
            res["dev_best"] = {"k": best["k"], "error": str(e)[:300]}
    res["wrappers_unchanged"] = all((run_dir / n).exists() and sha256_file(run_dir / n) == h
                                    for n, h in cfg.get("wrappers", {}).items())
    launch = json.loads((state / "launch.json").read_text()) if (state / "launch.json").exists() else None
    if launch:
        res["audit"] = agents.audit(launch.get("agent"), state, run_dir)
        res["launch"] = {k: launch.get(k) for k in ("agent", "model", "cost_usd", "seconds", "outcome")}
    (state / "score.json").write_text(json.dumps(res, indent=1))
    return res


def summary(res: dict) -> str:
    k, fin = res["primary"], res["final"]
    if "test" not in fin:
        return f"{res['run_id']}: ERROR {fin.get('error', '')[:200]}"
    line = (f"{res['run_id']}: test {k} {fin['test'][k]:.4f}   dev {fin['dev'][k]:.4f}   "
            f"deterministic {fin['deterministic']}   dev evaluations {len(res['dev_trajectory'])}")
    if "dev_best" in res and "test" in res["dev_best"]:
        line += f"   (dev-best #{res['dev_best']['k']}: test {res['dev_best']['test'][k]:.4f})"
    return line
