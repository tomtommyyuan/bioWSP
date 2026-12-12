"""Harness tests that need no API and no task data: workspace, sandbox, evaluator commands, the Gemini tool loop."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biowsp import config
from biowsp.families import Dense, render_card
from biowsp.harness import sandbox, workspace

WEIGHTS = """import numpy as np


def build(features, classes):
    W0 = np.zeros((len(classes), len(features)))
    W0[1, features.index("x1")] = 1.0
    return {"W0": W0, "b": np.zeros(len(classes))}
"""


class Toy(Dense):
    id, slug, title, domain, primary = "TOY-01", "toy", "Toy task", "TOY", "auroc"
    classes = ["neg", "pos"]

    def features(self):
        return ["x0", "x1", "x2"]

    def load(self, split):
        rng = np.random.default_rng({"dev": 1, "test": 2}[split])
        X = rng.normal(size=(200, 3))
        return X, (X[:, 1] > 0).astype(int)

    def synthetic(self):
        return np.random.default_rng(0).normal(size=(10, 3))

    def card(self, budget):
        return render_card("# Toy\n{{#dev}}\ndev: at most {{N}}\n{{/dev}}\n{{^dev}}\nno feedback\n{{/dev}}\nend\n", budget)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    for name in ("DATA", "RAW", "RUNS", "STATE"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    return tmp_path


def test_card_templates():
    t = "a\n{{#dev}}\nwith {{N}}\n{{/dev}}\n{{^dev}}\nwithout\n{{/dev}}\nz {{#dev}}x{{/dev}}."
    assert render_card(t, 0) == "a\nwithout\nz ."
    assert render_card(t, 7) == "a\nwith 7\nz x."


def test_sandbox_blocks_files_and_processes(tmp_path):
    (tmp_path / "weights.py").write_text("import subprocess\ndef build(f, c):\n    subprocess.run(['ls'])\n")
    with pytest.raises(sandbox.BuildError, match="not allowed"):
        sandbox.build_weights(tmp_path / "weights.py", ["a"], ["x", "y"])
    (tmp_path / "weights.py").write_text("def build(f, c):\n    return {'W0': open('/etc/hosts').read()}\n")
    with pytest.raises(sandbox.BuildError, match="not allowed"):
        sandbox.build_weights(tmp_path / "weights.py", ["a"], ["x", "y"])


def test_workspace_and_commands(home, monkeypatch):
    from biowsp.harness import evaluator

    task = Toy()
    rid = workspace.create(task, 1, None, "t")
    run_dir, state = config.RUNS / rid, config.STATE / rid
    assert (run_dir / "TASK.md").read_text() == "# Toy\ndev: at most 1\nend\n"
    assert {p.name for p in run_dir.iterdir()} == {"TASK.md", "classes.txt", "features.txt", "weights.py", "check.py",
                                                   "run.py", "eval_dev.py"}
    (run_dir / "weights.py").write_text(WEIGHTS)
    assert evaluator.check(task, run_dir) == 0
    assert evaluator.evaluate(task, run_dir, state, 1) == 0
    assert evaluator.evaluate(task, run_dir, state, 1) == 1            # budget exhausted
    log = [json.loads(line) for line in open(state / "evals.jsonl")]
    assert len(log) == 1 and log[0]["metrics"]["auroc"] == 1.0
    assert workspace.create(task, 0, None, "u") and not (config.RUNS / workspace.run_id("TOY-01", 0, None, "u") / "eval_dev.py").exists()


def test_gemini_loop_with_scripted_model(home, monkeypatch):
    from biowsp.harness.agents import gemini

    task = Toy()
    rid = workspace.create(task, 1, "gemini", "t")
    state, cfg = config.STATE / rid, json.loads((config.STATE / rid / "config.json").read_text())
    calls = [[("List", {})], [("Read", {"path": "TASK.md"})], [("Write", {"path": "weights.py", "content": WEIGHTS})],
             [("Check", {}), ("Eval", {})], [("Write", {"path": "TASK.md", "content": "x"})],
             [("Submit", {"note": "x1 is the signal."})]]
    seen = []

    def model(payload, seconds):
        seen.append(payload)
        parts = [{"functionCall": {"name": n, "args": a, "id": f"c{len(seen)}{i}"}} for i, (n, a) in enumerate(calls[len(seen) - 1])]
        return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}}

    def command(state_dir, cmd, arg=None):          # the evaluator in-process (the real one is a subprocess)
        from biowsp.harness import evaluator
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = {"check": lambda: evaluator.check(task, Path(cfg["run_dir"])),
                    "eval": lambda: evaluator.evaluate(task, Path(cfg["run_dir"]), state, 1)}[cmd]()
        return {"exit": code, "output": buf.getvalue()}

    monkeypatch.setattr(gemini, "command", command)
    out = gemini.run(state, cfg, "gemini-test", transport=model)
    assert out["outcome"] == "completed" and out["requests"] == 6
    assert (Path(cfg["run_dir"]) / "FINAL.md").read_text() == "x1 is the signal."
    tools = [json.loads(line) for line in open(state / "session_00.jsonl") if '"tool"' in line]
    results = {t["name"]: t["result"] for t in tools}
    assert "AUROC 1.0000" in results["Eval"]["output"]
    assert "read-only" in [t for t in tools if t["name"] == "Write"][-1]["result"]["error"]
    last = seen[-1]["contents"][-1]["parts"]                       # tool results go back as functionResponses
    assert all("functionResponse" in p for p in last)


def test_evaluator_runs_without_environment(home):
    """The workspace wrappers exec the evaluator in isolated mode with only the state folder as context."""
    rid = workspace.create(Toy(), 0, None, "t")
    run_dir = config.RUNS / rid
    p = subprocess.run(["python3", "run.py", "missing.py"], cwd=run_dir, env={"PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True)
    assert "usage: python3 run.py FILE.py" in p.stdout and p.returncode == 2
