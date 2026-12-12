"""Agent backends. Each one runs a single construction session in a run's workspace and talks to its provider's
native API with the provider's own credential:

  claude   Claude Code (headless) -> Anthropic Messages API     ANTHROPIC_API_KEY   default claude-opus-5-5
  codex    Codex CLI in a bubblewrap namespace -> OpenAI API    OPENAI_API_KEY      default gpt-6-astra
  gemini   built-in tool loop -> Gemini generateContent API     GEMINI_API_KEY      default gemini-4-argon

All three see the same workspace (TASK.md, classes.txt, features.txt, weights.py) and the same three commands
(check, run, eval_dev), served by the same evaluator. A session writes its transcript and launch.json into the
run's state folder, outside the workspace.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

from biowsp import config

AGENTS = ("claude", "codex", "gemini")
DEFAULT_MODEL = {"claude": "claude-opus-5-5", "codex": "gpt-6-astra", "gemini": "gemini-4-argon"}
FIRST = ("Read TASK.md in this folder and do the task it describes. You can only read and write files in this folder "
         "and run the commands that TASK.md lists, exactly as written there.")
NUDGE = ("You still have {left} of {budget} dev evaluations and there is no FINAL.md yet. Continue the task in TASK.md; "
         "when you are done, leave your final model in weights.py and write FINAL.md.")
NUDGE_NO_FINAL = "There is no FINAL.md yet. Finish the task in TASK.md: leave your final model in weights.py and write FINAL.md."

# An agent inherits no secret, token or project variable; its own credential is added back explicitly.
_DROP_PREFIXES = ("BIOWSP_", "SLURM_", "HF_", "HUGGING", "OPENAI_", "CODEX_", "ANTHROPIC_", "CLAUDE", "GEMINI_",
                  "GOOGLE_", "AWS_", "AZURE_", "GH_", "GITHUB_", "WANDB_")
_DROP_WORDS = ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "APIKEY", "CREDENTIAL")


def agent_env(keep: dict[str, str] | None = None) -> dict[str, str]:
    """The environment of an agent CLI. BIOWSP_AGENT_HOME, if set, is its HOME: a clean home without the user's own
    settings, skills, plugins or login."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(_DROP_PREFIXES) and not any(w in k.upper() for w in _DROP_WORDS)}
    env["DISABLE_AUTOUPDATER"] = "1"
    if os.environ.get("BIOWSP_AGENT_HOME"):
        env["HOME"] = os.environ["BIOWSP_AGENT_HOME"]
    env.update(keep or {})
    return env


def dev_used(state: Path) -> int:
    path = state / "budget.json"
    return json.loads(path.read_text())["used"] if path.exists() else 0


def _module(agent: str):
    if agent not in AGENTS:
        raise SystemExit(f"unknown agent {agent!r}: one of {', '.join(AGENTS)}")
    return importlib.import_module(f"{__name__}.{agent}")


def run(run_id: str, agent: str, model: str | None = None, **limits) -> dict:
    """Run one session of `agent` on an existing run; returns (and writes) launch.json."""
    from biowsp.harness.workspace import load_config

    state = config.STATE / run_id
    cfg = load_config(state)
    if (state / "launch.json").exists():
        raise SystemExit(f"{run_id} already has a session; a run is one fresh session")
    summary = _module(agent).run(state, cfg, model or DEFAULT_MODEL[agent], **limits)
    summary = {"run_id": run_id, "agent": agent, "task": cfg["task"], "budget": cfg["budget"], **summary}
    (state / "launch.json").write_text(json.dumps(summary, indent=1))
    return summary


def audit(agent: str | None, state: Path, run_dir: Path) -> dict:
    """Tool calls, shell commands, refused calls and paths outside the workspace, from the transcript."""
    return _module(agent).audit(state, run_dir) if agent in AGENTS else {}
