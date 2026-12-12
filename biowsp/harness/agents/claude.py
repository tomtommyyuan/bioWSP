"""Claude Code, headless, confined to the workspace.

`--restricted` confines file tools to the workspace and ignores settings files; the tools are Read, Edit, Write, Glob,
Grep and Bash, and Bash is limited to the three commands of the card under `--permission-mode dontAsk` (anything
else is refused without asking). The transcript (stream-json) goes to STATE/session_KK.jsonl. Requests go to the
Anthropic API with ANTHROPIC_API_KEY (ANTHROPIC_BASE_URL is honoured if set).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import FIRST, NUDGE, NUDGE_NO_FINAL, agent_env, dev_used


def command(binary: str, model: str, effort: str, max_usd: float, budget: int) -> list[str]:
    allowed = ["Read", "Edit", "Write", "Glob", "Grep", "Bash(python3 check.py)", "Bash(python3 run.py:*)"]
    if budget > 0:
        allowed.append("Bash(python3 eval_dev.py)")
    return [binary, "-p", "--model", model, "--effort", effort, "--restricted", "--strict-mcp-config",
            "--tools", "Read,Edit,Write,Glob,Grep,Bash", "--permission-mode", "dontAsk",
            "--allowedTools", *allowed, "--output-format", "stream-json", "--verbose", "--max-budget-usd", str(max_usd)]


def _session(cmd: list[str], cwd: Path, log: Path, timeout: int, env: dict) -> dict:
    t0 = time.time()
    with open(log, "w") as fh:
        try:
            code = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                  text=True, timeout=timeout, env=env).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    result, init = {}, {}
    for line in open(log, errors="replace"):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") == "result":
            result = d
        elif d.get("type") == "system" and d.get("subtype") == "init" and not init:
            init = d
    return {"exit": code, "seconds": round(time.time() - t0), "model": init.get("model"),
            "session_id": result.get("session_id") or init.get("session_id"), "cost_usd": result.get("total_cost_usd"),
            "turns": result.get("num_turns"), "is_error": result.get("is_error"), "log": log.name}


def run(state: Path, cfg: dict, model: str, effort: str = "high", max_usd: float = 8.0, nudges: int = 0,
        timeout: int = 5400) -> dict:
    binary = shutil.which("claude")
    if not binary:
        raise SystemExit("the `claude` CLI (Claude Code) is not on PATH")
    binary = os.path.realpath(binary)
    keep = {k: os.environ[k] for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN")
            if os.environ.get(k)}
    env = agent_env(keep)
    version = subprocess.run([binary, "--version"], capture_output=True, text=True, env=env, timeout=60).stdout.strip()
    run_dir, budget = Path(cfg["run_dir"]), cfg["budget"]
    base = command(binary, model, effort, max_usd, budget)
    sessions, sid, prompt = [], None, FIRST
    for k in range(1 + nudges):
        s = _session(base + (["--resume", sid] if sid else []) + [prompt], run_dir, state / f"session_{k:02d}.jsonl",
                     timeout, env)
        sessions.append(s | {"prompt": prompt})
        sid = s["session_id"] or sid
        used = dev_used(state)
        if not sid or (run_dir / "FINAL.md").exists():
            break
        prompt = NUDGE.format(left=budget - used, budget=budget) if budget > used else NUDGE_NO_FINAL
    return {"model": model, "effort": effort, "cli": {"name": "claude", "version": version},
            "cost_usd": sum(s["cost_usd"] or 0 for s in sessions), "seconds": sum(s["seconds"] for s in sessions),
            "outcome": "completed" if all(s["exit"] == 0 and s["is_error"] is False for s in sessions) else "error",
            "sessions": sessions}


def audit(state: Path, run_dir: Path) -> dict:
    tools, bash, refused, outside = {}, {}, [], []
    root = str(run_dir.resolve())
    for log in sorted(state.glob("session_*.jsonl")):
        for line in open(log, errors="replace"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = d.get("message", {})
            if d.get("type") == "assistant":
                for c in msg.get("content", []):
                    if c.get("type") != "tool_use":
                        continue
                    tools[c["name"]] = tools.get(c["name"], 0) + 1
                    inp = c.get("input", {})
                    if c["name"] == "Bash":
                        bash[inp.get("command", "")] = bash.get(inp.get("command", ""), 0) + 1
                    p = inp.get("file_path") or inp.get("path")
                    if p and not str(Path(p).resolve()).startswith(root):
                        outside.append(f"{c['name']} {p}")
            if d.get("type") == "user" and isinstance(msg.get("content"), list):
                for c in msg["content"]:
                    if c.get("type") == "tool_result" and c.get("is_error"):
                        txt = c.get("content")
                        txt = txt if isinstance(txt, str) else json.dumps(txt)
                        if any(w in txt.lower() for w in ("denied", "outside", "permission")):
                            refused.append(txt[:200])
    return {"tools": tools, "bash_commands": bash, "refused_calls": refused, "paths_outside_run": outside}
