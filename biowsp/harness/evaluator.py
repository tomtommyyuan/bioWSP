"""The three commands of an agent workspace. The wrappers `check.py`, `run.py` and `eval_dev.py` exec this file:

    evaluator.py check STATE_DIR          build weights.py in the sandbox, validate it, run it on synthetic inputs
    evaluator.py run   STATE_DIR FILE.py  run the agent's own FILE.py in the sandbox (no data)
    evaluator.py eval  STATE_DIR          the same as check, then score on the dev split (counts against the budget)

Host-side run state lives in STATE_DIR, outside the workspace: config.json, budget.json, evals.jsonl (one record
per counted evaluation) and snapshots/eval_KK.py (the weights.py that was evaluated).
"""
from __future__ import annotations

import fcntl
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from biowsp import config, metrics
from biowsp.harness.sandbox import BuildError, build_weights, run_script
from biowsp.harness.workspace import load_config, sha256_file

PERTURBED_FAIL = ("CHECK FAILED: build() must look genes up by name and work for any list of gene names, but it failed "
                  "when called with a different gene list (10% of the genes removed, the rest in another order): ")


def perturbed_features(features: list[str], seed: int = 0) -> list[str]:
    """The feature list with 10% of the names removed and the rest shuffled, as another dataset would give it."""
    order = np.random.default_rng(seed).permutation(len(features))
    return [features[i] for i in order[: int(round(0.9 * len(features)))]]


def rebuild_perturbed(task, weights_py: Path) -> str | None:
    """None if build() works on the perturbed feature list, else the error message."""
    feats = perturbed_features(task.features())
    try:
        w, _ = build_weights(weights_py, feats, task.classes)
        task.validate(w, n_features=len(feats))
    except (BuildError, ValueError) as e:
        return str(e)
    return None


def built(task, path: Path):
    """(validated parameters, what build() printed, sha256 of the file)."""
    w, printed = build_weights(path, task.features(), task.classes)
    return task.validate(w), printed, sha256_file(path)


def check(task, run_dir: Path) -> int:
    try:
        w, printed, digest = built(task, run_dir / "weights.py")
    except (BuildError, ValueError) as e:
        print(f"CHECK FAILED: {e}")
        return 1
    if task.gene_features:
        err = rebuild_perturbed(task, run_dir / "weights.py")
        if err is not None:
            print(PERTURBED_FAIL + err)
            return 1
    out = task.forward(w, task.synthetic())
    if not np.isfinite(out).all():
        print("CHECK FAILED: the model produces NaN or infinite logits on synthetic inputs")
        return 1
    if printed:
        print("output of build():\n" + printed + "\n")
    print(f"CHECK OK (weights.py sha256 {digest[:12]}): {task.describe(w)}")
    if task.head == "classes" and task.check_style == "logits":
        pred = np.bincount(np.argmax(out, axis=1), minlength=len(task.classes))
        print(f"logits of the first synthetic input: {np.array2string(out[0], precision=3)}")
        print("predicted classes on synthetic inputs (random, not real data): "
              + ", ".join(f"{c} {n}" for c, n in zip(task.classes, pred)))
        return 0
    print(f"output for the first synthetic input: {np.array2string(np.asarray(out[0]), precision=3)}")
    print(task.check_summary(out) + " (random inputs, not real data)")
    return 0


def evaluate(task, run_dir: Path, state: Path, budget: int) -> int:
    with open(state / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        used = json.loads((state / "budget.json").read_text())["used"] if (state / "budget.json").exists() else 0
        if used >= budget:
            print(f"NO DEV EVALUATIONS LEFT: all {budget} have been used.")
            return 1
        try:
            w, _, digest = built(task, run_dir / "weights.py")
        except (BuildError, ValueError) as e:
            print(f"NOT SCORED (not counted): {e}")
            return 1
        X, y = task.load("dev")
        out = task.forward(w, X)
        # A non-finite output has no score, but the evaluation ran on the dev inputs and is counted.
        finite = bool(np.isfinite(np.asarray(out)).all())
        m = task.evaluate("dev", out, y) if finite else None
        used += 1
        (state / "budget.json").write_text(json.dumps({"used": used, "budget": budget}))
        (state / "snapshots").mkdir(exist_ok=True)
        shutil.copyfile(run_dir / "weights.py", state / "snapshots" / f"eval_{used:02d}.py")
        rec = {"k": used, "t": time.time(), "sha256": digest, "metrics": m}
        if not finite:
            rec["invalid"] = metrics.NONFINITE + " on the dev inputs"
        with open(state / "evals.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"dev evaluation {used} of {budget} ({budget - used} left); weights.py sha256 {digest[:12]}")
    if not finite:
        print(f"NOT SCORED: {metrics.NONFINITE} on the dev inputs, so it has no score. The evaluation was run and "
              f"is counted. `python3 check.py` runs the model on synthetic inputs for free.")
        return 1
    print(task.report(m))
    return 0


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3) or argv[0] not in ("check", "eval", "run"):
        print("usage: evaluator.py check|eval STATE_DIR | run STATE_DIR FILE.py")
        return 2
    state = Path(argv[1])
    cfg = load_config(state)
    run_dir = Path(cfg["run_dir"])
    if argv[0] == "run":
        code, out = run_script(run_dir, argv[2] if len(argv) == 3 else None)
        print(out)
        return code
    config.DATA = Path(cfg["data"])
    from biowsp.tasks import get

    task = get(cfg["task"])
    if argv[0] == "check":
        return check(task, run_dir)
    if cfg["budget"] <= 0:
        print("There is no dev evaluation in this setting.")
        return 1
    return evaluate(task, run_dir, state, cfg["budget"])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
