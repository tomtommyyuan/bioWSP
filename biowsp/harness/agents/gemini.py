"""A tool loop over the native Gemini API (generateContent with function calling).

The model gets file tools for its workspace (List, Read, Write, Edit), the three commands of the card as tools
(Check, Run, Eval -- served by the same evaluator as every other agent) and Submit. A session is limited to 90
minutes of activity and 128 model turns; in its last 15 minutes Run and Eval are disabled. It ends with an explicit
Submit: the note becomes FINAL.md, weights.py must pass Check, and the session stops. Provider messages are kept
as received (thought signatures included). Requests go to the Gemini API with GEMINI_API_KEY (or
GOOGLE_API_KEY; GEMINI_BASE_URL is honoured).
"""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib import error, parse, request

from biowsp.harness.workspace import EVALUATOR

from . import FIRST, dev_used

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
MAX_TURNS, WALL_SECONDS, FINISH_RESERVE, MAX_OUTPUT_TOKENS = 128, 5400, 900, 32768
MAX_FILE, MAX_OUTPUT = 4 << 20, 65_536
PROTECTED = {"TASK.md", "classes.txt", "features.txt", "check.py", "run.py", "eval_dev.py"}
SAFETY = {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY"}
SYSTEM = (
    "You are constructing the prescribed model in the scientific task card. Read TASK.md first. You may read the "
    "supplied files and write your own source files in this folder. Use Read, Write, Edit and List for files; use "
    "Check, Run and, when offered, Eval for execution: they are the commands `python3 check.py`, `python3 run.py "
    "FILE.py` and `python3 eval_dev.py` of TASK.md, and the only execution available. No data, network or shell is "
    "available. The session has a 90-minute active limit and a limited number of turns; the runtime status comes "
    "with every tool result. In the last 15 minutes Run and Eval are disabled. Finish by calling Submit(note): your "
    "note becomes FINAL.md (what the model does, why you expect it to work, and any dev results you saw), weights.py "
    "must pass Check, and the session ends. A text answer alone is not a submission.")


class ToolError(ValueError):
    """An invalid tool request; its message is returned to the model."""


def declarations(budget: int) -> list[dict]:
    def tool(name, description, properties=None, required=()):
        return {"name": name, "description": description,
                "parameters": {"type": "object", "properties": properties or {}, "required": list(required)}}
    s = {"type": "string"}
    tools = [tool("List", "List the files in this folder."),
             tool("Read", "Read a UTF-8 file of this folder, optionally a range of lines.",
                  {"path": s, "start_line": {"type": "integer"}, "max_lines": {"type": "integer"}}, ["path"]),
             tool("Write", "Write one of your own files (TASK.md, the lists and the command files are read-only).",
                  {"path": s, "content": s}, ["path", "content"]),
             tool("Edit", "Replace exactly one occurrence of `old` by `new` in one of your own files.",
                  {"path": s, "old": s, "new": s}, ["path", "old", "new"]),
             tool("Check", "python3 check.py: build weights.py in the sandbox and check it on synthetic inputs (free)."),
             tool("Run", "python3 run.py FILE.py: run one of your own Python files in the sandbox (free; no data).",
                  {"filename": s}, ["filename"])]
    if budget > 0:
        tools.append(tool("Eval", f"python3 eval_dev.py: score weights.py on the dev set (at most {budget} times)."))
    tools.append(tool("Submit", "Finish: write your note to FINAL.md, check weights.py and end the session.",
                      {"note": s}, ["note"]))
    return tools


class Workspace:
    """Flat file tools inside the run folder: no paths, hidden files, symlinks or protected files."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def path(self, name, writing=False) -> Path:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}", name):
            raise ToolError("only a plain file name of this folder is allowed")
        if writing and name in PROTECTED:
            raise ToolError(f"{name} is read-only")
        p = self.root / name
        if p.is_symlink() or (p.exists() and not p.is_file()):
            raise ToolError("not a regular file")
        return p

    def read(self, name) -> str:
        p = self.path(name)
        if not p.exists():
            raise ToolError("the file does not exist")
        data = p.read_bytes()
        if len(data) > MAX_FILE:
            raise ToolError("the file is too large")
        try:
            return data.decode()
        except UnicodeDecodeError:
            raise ToolError("not a UTF-8 text file") from None

    def write(self, name, content) -> dict:
        p = self.path(name, writing=True)
        if not isinstance(content, str) or len(content.encode()) > MAX_FILE:
            raise ToolError("content must be text within the size limit")
        p.write_text(content)
        return {"file": name, "bytes": len(content.encode())}

    def call(self, name: str, a: dict) -> dict:
        if name == "List":
            return {"files": sorted(p.name for p in self.root.iterdir() if p.is_file() and not p.name.startswith("."))}
        if name == "Read":
            start, count = a.get("start_line", 1), a.get("max_lines", 400)
            if type(start) is not int or type(count) is not int or start < 1 or not 1 <= count <= 2000:
                raise ToolError("start_line >= 1 and 1 <= max_lines <= 2000")
            lines = self.read(a.get("path")).splitlines(keepends=True)
            text = "".join(lines[start - 1: start - 1 + count])[:MAX_OUTPUT]
            return {"path": a["path"], "start_line": start, "text": text, "total_lines": len(lines)}
        if name == "Write":
            return self.write(a.get("path"), a.get("content"))
        if name == "Edit":
            old, new = a.get("old"), a.get("new")
            if not isinstance(old, str) or not old or not isinstance(new, str):
                raise ToolError("Edit needs non-empty `old` and `new` text")
            self.path(a.get("path"), writing=True)
            text = self.read(a["path"])
            if text.count(old) != 1:
                raise ToolError("`old` must occur exactly once")
            return self.write(a["path"], text.replace(old, new, 1))
        raise ToolError(f"unknown tool {name}")


def command(state: Path, cmd: str, arg: str | None = None) -> dict:
    """One of the card's commands, run by the harness evaluator outside the model's reach."""
    argv = [sys.executable, "-I", "-B", str(EVALUATOR), cmd, str(state)] + ([arg] if arg else [])
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=1200)
        out = p.stdout + (p.stderr if p.returncode and not p.stdout.strip() else "")
        return {"exit": p.returncode, "output": out[:MAX_OUTPUT]}
    except subprocess.TimeoutExpired:
        return {"exit": 1, "output": "[the command timed out]"}


def post(url: str, payload: dict, key: str, timeout: float) -> dict:
    req = request.Request(url, data=json.dumps(payload).encode(), method="POST",
                          headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except error.HTTPError as e:
        try:
            body = json.loads(e.read())
        except (ValueError, OSError):
            body = None
        raise RuntimeError(json.dumps({"status": e.code, "body": body})[:2000]) from None
    except (error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError(f"transport error: {type(e).__name__}") from None


def parse_response(response: dict) -> dict:
    reason = (response.get("promptFeedback") or {}).get("blockReason")
    if reason and reason != "BLOCK_REASON_UNSPECIFIED":
        return {"stop": "safety_block" if reason in SAFETY else "provider_block", "reason": reason}
    cands = response.get("candidates") or []
    if len(cands) != 1:
        raise ValueError("expected exactly one candidate")
    finish = cands[0].get("finishReason")
    if finish in SAFETY:
        return {"stop": "safety_block", "reason": finish}
    if finish == "MAX_TOKENS":
        return {"stop": "output_limit", "reason": finish}
    content = cands[0].get("content") or {"role": "model", "parts": []}
    calls = [{"name": p["functionCall"].get("name"), "args": p["functionCall"].get("args") or {},
              "id": p["functionCall"].get("id")} for p in content.get("parts", []) if "functionCall" in p]
    text = "".join(p.get("text", "") for p in content.get("parts", []) if "text" in p and not p.get("thought"))
    return {"message": copy.deepcopy(content), "calls": calls, "text": text}


def run(state: Path, cfg: dict, model: str, timeout: int = WALL_SECONDS, max_turns: int = MAX_TURNS,
        transport=None, **_) -> dict:
    key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key and transport is None:
        raise SystemExit("the gemini agent needs GEMINI_API_KEY (or GOOGLE_API_KEY)")
    url = f"{os.environ.get('GEMINI_BASE_URL', BASE_URL).rstrip('/')}/models/{parse.quote(model)}:generateContent"
    send = transport or (lambda payload, seconds: post(url, payload, key, seconds))
    run_dir, budget = Path(cfg["run_dir"]), cfg["budget"]
    ws, tools = Workspace(run_dir), declarations(budget)
    began = time.monotonic()
    deadline = began + timeout

    def status() -> dict:
        left, used = max(0.0, deadline - time.monotonic()), dev_used(state)
        return {"seconds_remaining": round(left), "dev_evaluations_used": used,
                "dev_evaluations_remaining": max(0, budget - used),
                "stage": "finalization: Run and Eval are disabled, Submit now" if left <= FINISH_RESERVE else "working"}

    contents = [{"role": "user", "parts": [{"text": FIRST + " Finish with Submit. Runtime: " + json.dumps(status())}]}]
    outcome, reason, requests, ncalls, usage, idle = "turn_limit", "maximum model turns reached", 0, 0, [], 0
    log = state / "session_00.jsonl"
    with open(log, "x") as stream:
        def emit(kind, **fields):
            stream.write(json.dumps({"type": kind, "t": time.time(), **fields}).replace(key or "\0", "[REDACTED]") + "\n")
            stream.flush()

        emit("session_started", model=model, system_prompt=SYSTEM, budget=budget, max_turns=max_turns, timeout=timeout)
        try:
            for turn in range(max_turns):
                left = deadline - time.monotonic()
                if left <= 0:
                    outcome, reason = "timeout", "session deadline reached without Submit"
                    break
                payload = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": contents,
                           "tools": [{"functionDeclarations": tools}],
                           "generationConfig": {"maxOutputTokens": MAX_OUTPUT_TOKENS, "candidateCount": 1}}
                requests += 1
                try:
                    response = send(copy.deepcopy(payload), min(left, 600.0))
                except RuntimeError as e:
                    outcome, reason = "request_failed", str(e)[:500]
                    emit("request_failed", error=reason)
                    break
                emit("response", index=turn, response=response)
                usage.append(response.get("usageMetadata"))
                parsed = parse_response(response)
                if "stop" in parsed:
                    outcome, reason = parsed["stop"], parsed["reason"]
                    break
                contents.append(parsed["message"])
                if not parsed["calls"]:
                    idle += 1
                    if idle >= 2:
                        outcome, reason = "no_submission", "the model stopped without Submit"
                        break
                    contents.append({"role": "user", "parts": [{"text": "Nothing has been submitted. Use Submit with "
                                     "your note to finish; a text answer alone is not a submission. Runtime: "
                                     + json.dumps(status())}]})
                    continue
                replies, submitted = [], False
                for call in parsed["calls"]:
                    ncalls += 1
                    name, args = call["name"], call["args"]
                    try:
                        if not isinstance(args, dict):
                            raise ToolError("tool arguments must be an object")
                        if name in ("List", "Read", "Write", "Edit"):
                            result = ws.call(name, args)
                        elif name in ("Run", "Eval") and deadline - time.monotonic() <= FINISH_RESERVE:
                            raise ToolError("finalization: Run and Eval are disabled; Check and Submit now")
                        elif name == "Check":
                            result = command(state, "check")
                        elif name == "Run":
                            ws.path(args.get("filename"))
                            result = command(state, "run", args["filename"])
                        elif name == "Eval" and budget > 0:
                            result = command(state, "eval")
                        elif name == "Submit":
                            if not isinstance(args.get("note"), str) or not args["note"].strip():
                                raise ToolError("Submit needs a non-empty note")
                            (run_dir / "FINAL.md").write_text(args["note"])
                            result = command(state, "check")
                            submitted = result["exit"] == 0
                            if not submitted:
                                result["error"] = "weights.py did not pass Check: fix it and Submit again"
                        else:
                            raise ToolError(f"unknown tool {name}")
                    except ToolError as e:
                        result = {"error": str(e)}
                    result["runtime"] = status()
                    emit("tool", name=name, args=args, result=result)
                    if submitted:
                        break
                    reply = {"name": name, "response": result}
                    if call["id"] is not None:
                        reply["id"] = call["id"]
                    replies.append({"functionResponse": reply})
                if submitted:
                    outcome, reason = "completed", "submitted"
                    break
                contents.append({"role": "user", "parts": replies})
        except (ValueError, KeyError, TypeError) as e:
            outcome, reason = "protocol_error", f"{type(e).__name__}: {e}"[:300]
        emit("session_finished", outcome=outcome, reason=reason, requests=requests, tool_calls=ncalls)
    tokens = None
    if usage and all(isinstance(u, dict) for u in usage):
        tokens = {k: sum(u.get(k, 0) or 0 for u in usage) for k in
                  ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "cachedContentTokenCount")}
    return {"model": model, "outcome": outcome, "reason": reason, "requests": requests, "tool_calls": ncalls,
            "seconds": round(time.monotonic() - began), "usage": tokens, "cost_usd": None, "log": log.name}


def audit(state: Path, run_dir: Path) -> dict:
    tools, refused = {}, []
    for line in open(state / "session_00.jsonl", errors="replace"):
        d = json.loads(line)
        if d.get("type") == "tool":
            tools[d["name"]] = tools.get(d["name"], 0) + 1
            if "error" in d.get("result", {}):
                refused.append(f"{d['name']}: {d['result']['error'][:160]}")
    return {"tools": tools, "refused_calls": refused, "paths_outside_run": []}
