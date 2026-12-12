"""Codex CLI (`codex exec`), confined in three layers (Linux; needs bubblewrap):

1. A bubblewrap mount namespace: the agent sees /usr (read-only, every Python interpreter replaced by a command
   shim and the Python libraries hidden), a minimal /etc, the Codex binary, its own CODEX_HOME, a private /tmp and
   the workspace (read-write). The data, the harness, the run state and the home directories do not exist in it.
2. Codex's own sandbox for every command: workspace-write, network off, approvals never.
3. Inside the namespace `python3` accepts exactly `python3 check.py`, `python3 run.py FILE.py` and
   `python3 eval_dev.py`; a broker outside the namespace runs them with the same evaluator as every other agent.

Requests go to the OpenAI Responses API with OPENAI_API_KEY (or CODEX_API_KEY; OPENAI_BASE_URL is honoured).
Binaries: `codex` and `bwrap` from $BIOWSP_CODEX_DIR (default: PATH). Cost is token usage at list prices.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from biowsp.harness.workspace import COMMANDS, EVALUATOR, sha256_file

from . import FIRST, NUDGE, NUDGE_NO_FINAL, dev_used

PRICES = {"gpt-6-astra": {"input": 10.0, "cached_input": 1.0, "cache_write": 12.5, "output": 50.0}}  # USD / 1M tokens
CONTEXT = {"gpt-6-astra": (272_000, 244_800)}       # window, auto-compaction limit
COMMAND_TIMEOUT = 1200

CONFIG = """model = "{model}"
model_reasoning_effort = "{effort}"
approval_policy = "never"
sandbox_mode = "workspace-write"
web_search = "disabled"
project_doc_max_bytes = 0
model_reasoning_summary = "auto"
model_context_window = {ctx}
model_auto_compact_token_limit = {compact}

[sandbox_workspace_write]
network_access = false
exclude_tmpdir_env_var = true
exclude_slash_tmp = true

[shell_environment_policy]
inherit = "core"

[agents]
enabled = false

[features]
multi_agent = false
apps = false
plugins = false
remote_plugin = false
browser_use = false
browser_use_external = false
browser_use_full_cdp_access = false
in_app_browser = false
computer_use = false
image_generation = false
view_image = false
hooks = false
goals = false
skill_search = false
tool_suggest = false

[skills]
include_instructions = false

[skills.bundled]
enabled = false

[tools.experimental_request_user_input]
enabled = false
"""
PROVIDER = """
[model_providers.biowsp]
name = "biowsp"
base_url = "{url}"
env_key = "CODEX_API_KEY"
wire_api = "responses"
"""
SHIM = """#!/bin/sh
# python3 runs only the three commands of TASK.md; they are executed outside this sandbox.
case "$1" in
  check.py|./check.py) [ $# -eq 1 ] && exec /bin/sh /opt/biowsp/bin/client check "" ;;
  eval_dev.py|./eval_dev.py) [ $# -eq 1 ] && exec /bin/sh /opt/biowsp/bin/client eval "" ;;
  run.py|./run.py) [ $# -eq 2 ] && exec /bin/sh /opt/biowsp/bin/client run "$2" ;;
esac
echo "python3 is restricted here: the only commands are python3 check.py, python3 run.py FILE.py and python3 eval_dev.py (run from this folder)" >&2
exit 126
"""
CLIENT = """#!/bin/sh
D={io}
case "$1" in check|eval|run) ;; *) exit 2 ;; esac
case "$2" in */*) echo "usage: python3 run.py FILE.py   (FILE.py: one of your own Python files in this folder)"; exit 2 ;; esac
id="$(date +%s%N)-$$"
printf '%s\\n%s\\n' "$1" "$2" > "$D/requests/$id.tmp" && mv "$D/requests/$id.tmp" "$D/requests/$id.req" || exit 1
n=0
while [ ! -f "$D/responses/$id.done" ]; do
  sleep 0.2; n=$((n + 1))
  if [ $n -gt {polls} ]; then echo "no answer from the evaluator after {minutes} minutes" >&2; exit 1; fi
done
cat "$D/responses/$id.out"
exit "$(cat "$D/responses/$id.code")"
"""
WRAPPER_DOC = '''"""{doc}

Codex runs: `python3 {fname}` is executed outside the sandbox through the BioWSP command shim (same evaluator and
output as everywhere else). This file itself is not run."""
'''


def _bin(name: str) -> Path:
    d = os.environ.get("BIOWSP_CODEX_DIR")
    path = Path(d) / name if d else (Path(shutil.which(name)) if shutil.which(name) else None)
    if path is None or not path.exists():
        raise SystemExit(f"`{name}` not found (set BIOWSP_CODEX_DIR or put it on PATH); the codex agent needs Linux "
                         f"with bubblewrap")
    return path


class Broker(threading.Thread):
    """Runs the agent's three commands outside the namespace with the harness evaluator."""

    def __init__(self, state: Path, io: Path, timeout: int = COMMAND_TIMEOUT):
        super().__init__(daemon=True)
        self.state, self.io, self.timeout, self.stop, self.handled = state, io, timeout, threading.Event(), []

    def run(self) -> None:
        req_dir, resp_dir = self.io / "requests", self.io / "responses"
        while not self.stop.is_set():
            for req in sorted(req_dir.glob("*.req")):
                rid = req.stem
                try:
                    cmd, arg = (req.read_text().split("\n") + ["", ""])[:2]
                except OSError:
                    continue
                req.unlink(missing_ok=True)
                if not re.fullmatch(r"[0-9]+-[0-9]+", rid) or cmd not in ("check", "eval", "run") or \
                        (cmd == "run" and not re.fullmatch(r"[A-Za-z0-9_.\-]+", arg or "")):
                    out, code = "usage: python3 check.py | python3 run.py FILE.py | python3 eval_dev.py\n", 2
                else:
                    argv = [sys.executable, "-I", "-B", str(EVALUATOR), cmd, str(self.state)] + ([arg] if cmd == "run" else [])
                    try:
                        p = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout)
                        out, code = p.stdout + (p.stderr if p.returncode and not p.stdout.strip() else ""), p.returncode
                    except subprocess.TimeoutExpired:
                        out, code = "[the command timed out]\n", 1
                (resp_dir / f"{rid}.out").write_text(out)
                (resp_dir / f"{rid}.code").write_text(str(code))
                (resp_dir / f"{rid}.done").write_text("")
                self.handled.append({"t": time.time(), "cmd": cmd, "arg": arg, "code": code})
            time.sleep(0.2)


def _prepare(state: Path, cfg: dict, model: str, effort: str) -> dict:
    run_dir = Path(cfg["run_dir"])
    home, nsbin, io = state / "codex_home", state / "ns_bin", run_dir / ".biowsp"
    for d in (home, nsbin, io / "requests", io / "responses"):
        d.mkdir(parents=True, exist_ok=True)
    os.chmod(home, 0o700)
    ctx, compact = CONTEXT.get(model, CONTEXT["gpt-6-astra"])
    url = os.environ.get("OPENAI_BASE_URL")
    text = CONFIG.format(model=model, effort=effort, ctx=ctx, compact=compact)
    (home / "config.toml").write_text(('model_provider = "biowsp"\n' + text + PROVIDER.format(url=url)) if url else text)
    (nsbin / "python3").write_text(SHIM)
    (nsbin / "client").write_text(CLIENT.format(io=io, polls=5 * COMMAND_TIMEOUT, minutes=COMMAND_TIMEOUT // 60))
    for f in nsbin.iterdir():
        f.chmod(0o755)
    for fname, (_, doc) in COMMANDS.items():          # the wrappers are documentation here; the shim runs them
        path = run_dir / fname
        if path.exists():
            path.chmod(0o644)
            path.write_text(WRAPPER_DOC.format(doc=doc.format(budget=cfg["budget"]), fname=fname))
            path.chmod(0o444)
            cfg["wrappers"][fname] = sha256_file(path)
    (state / "config.json").write_text(json.dumps(cfg, indent=1))
    return {"home": home, "nsbin": nsbin, "io": io, "run_dir": run_dir}


def _namespace(paths: dict, codex: Path, bwrap: Path) -> list[str]:
    run_dir, home, nsbin = paths["run_dir"], paths["home"], paths["nsbin"]
    a = [str(bwrap), "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-cgroup-try",
         "--share-net", "--die-with-parent", "--new-session",
         "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
         "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin"]
    for f in ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/etc/passwd", "/etc/group", "/etc/localtime",
              "/etc/ssl", "/etc/ca-certificates", "/etc/host.conf", "/etc/gai.conf"):
        if os.path.exists(f):
            a += ["--ro-bind", f, f]
    for py in sorted({str(p) for p in Path("/usr/bin").glob("python*")} | {str(p) for p in Path("/usr/local/bin").glob("python*")}):
        a += ["--ro-bind", str(nsbin / "python3"), py]
    for lib in sorted(set(Path("/usr/lib").glob("python3*")) | set(Path("/usr/local/lib").glob("python3*"))):
        a += ["--tmpfs", str(lib)]
    a += ["--ro-bind", str(nsbin), "/opt/biowsp/bin", "--ro-bind", str(codex), "/opt/codex/codex",
          "--ro-bind", str(bwrap), "/opt/codex/bwrap"]
    helper = codex.with_name("codex-code-mode-host")
    if helper.exists():
        a += ["--ro-bind", str(helper), "/opt/codex/codex-code-mode-host"]
    a += ["--bind", str(home), "/codex_home", "--ro-bind", str(home / "config.toml"), "/codex_home/config.toml",
          "--bind", str(run_dir), str(run_dir), "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
          "--chdir", str(run_dir)]
    return a


def _events(log: Path) -> dict:
    out = {"thread_id": None, "usage": None, "errors": [], "turn_completed": False}
    for line in open(log, errors="replace"):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = d.get("type")
        if t == "thread.started":
            out["thread_id"] = d.get("thread_id")
        elif t == "turn.completed":
            out["usage"], out["turn_completed"] = d.get("usage"), True
        elif t in ("turn.failed", "error"):
            out["errors"].append(json.dumps(d)[:500])
    return out


def _cost(model: str, usage: dict | None) -> float | None:
    pr = PRICES.get(model)
    if not usage or not pr:
        return None
    cached, write = usage.get("cached_input_tokens", 0) or 0, usage.get("cache_write_input_tokens", 0) or 0
    fresh = max(0, (usage.get("input_tokens", 0) or 0) - cached - write)
    return (fresh * pr["input"] + cached * pr["cached_input"] + write * pr["cache_write"]
            + (usage.get("output_tokens", 0) or 0) * pr["output"]) / 1e6


def run(state: Path, cfg: dict, model: str, effort: str = "high", nudges: int = 0, timeout: int = 5400,
        **_) -> dict:
    codex, bwrap = _bin("codex"), _bin("bwrap")
    key = os.environ.get("CODEX_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("the codex agent needs OPENAI_API_KEY (or CODEX_API_KEY)")
    version = subprocess.run([str(codex), "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
    paths = _prepare(state, cfg, model, effort)
    env = {"PATH": "/opt/biowsp/bin:/opt/codex:/usr/bin:/bin", "HOME": "/codex_home", "CODEX_HOME": "/codex_home",
           "CODEX_API_KEY": key, "LANG": "C.UTF-8", "TERM": "dumb", "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
           "DISABLE_AUTOUPDATER": "1", "CODEX_DISABLE_UPDATE_CHECK": "1"}
    ns = _namespace(paths, codex, bwrap)
    broker = Broker(state, paths["io"])
    broker.start()
    run_dir, budget = paths["run_dir"], cfg["budget"]
    sessions, tid, prompt, prev = [], None, FIRST, None
    try:
        for k in range(1 + nudges):
            (paths["home"] / "last_messages").mkdir(exist_ok=True)
            cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "--strict-config",
                   "-o", f"/codex_home/last_messages/turn_{k:02d}.txt"] + (["resume", tid] if tid else []) + ["-"]
            log, t0 = state / f"session_{k:02d}.jsonl", time.time()
            with open(log, "w") as fh:
                try:
                    code = subprocess.run(ns + cmd, input=prompt, stdout=fh, stderr=subprocess.PIPE, text=True,
                                          timeout=timeout, env=env).returncode
                except subprocess.TimeoutExpired:
                    code = "timeout"
            ev = _events(log)
            tid = ev["thread_id"] or tid
            usage = ev["usage"]          # thread totals; this session's usage is the difference
            turn = {u: (usage.get(u, 0) or 0) - ((prev or {}).get(u, 0) or 0) for u in usage} if usage else None
            prev = usage or prev
            sessions.append({"exit": code, "seconds": round(time.time() - t0), "usage": turn, "cost_usd": _cost(model, turn),
                             "turn_completed": ev["turn_completed"], "errors": ev["errors"][:5], "log": log.name,
                             "prompt": prompt})
            if not tid or (run_dir / "FINAL.md").exists():
                break
            used = dev_used(state)
            prompt = NUDGE.format(left=budget - used, budget=budget) if budget > used else NUDGE_NO_FINAL
    finally:
        broker.stop.set()
        broker.join(timeout=5)
    costs = [s["cost_usd"] for s in sessions]
    ok = all(s["exit"] == 0 and not s["errors"] and s["turn_completed"] for s in sessions)
    return {"model": model, "effort": effort, "cli": {"name": "codex", "version": version}, "prices": PRICES.get(model),
            "cost_usd": None if any(c is None for c in costs) else sum(costs),
            "seconds": sum(s["seconds"] for s in sessions), "outcome": "completed" if ok else "error",
            "sessions": sessions, "broker": broker.handled}


def audit(state: Path, run_dir: Path) -> dict:
    tools, bash, refused, outside = {}, {}, [], []
    root = str(run_dir.resolve())
    for log in sorted(state.glob("session_*.jsonl")):
        for line in open(log, errors="replace"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            it = d.get("item", {})
            if d.get("type") != "item.completed" or it.get("type") in ("agent_message", "reasoning", "error", None):
                continue
            tools[it["type"]] = tools.get(it["type"], 0) + 1
            if it["type"] == "command_execution":
                cmd, text = it.get("command", ""), it.get("aggregated_output", "")
                bash[cmd] = bash.get(cmd, 0) + 1
                if it.get("exit_code") == 126 or re.search(r"Read-only file system|python3 is restricted|Operation not "
                                                           r"permitted|Could not resolve host|Permission denied", text):
                    refused.append(f"{cmd[:120]} -> {text[:160]}")
            elif it["type"] == "file_change":
                for ch in it.get("changes", []):
                    p = ch.get("path") or ""
                    if p and not str(Path(p).resolve()).startswith(root):
                        outside.append(f"file_change {p}")
    launch = json.loads((state / "launch.json").read_text()) if (state / "launch.json").exists() else {}
    return {"tools": tools, "bash_commands": bash, "refused_calls": refused, "paths_outside_run": outside,
            "broker": launch.get("broker", [])}
