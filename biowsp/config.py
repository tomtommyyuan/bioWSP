"""Where BioWSP keeps data and runs. Every location can be moved with an environment variable.

  BIOWSP_HOME   default ~/.biowsp
  BIOWSP_DATA   prepared splits, one folder per task       (default $BIOWSP_HOME/data/<TASK-ID>/)
  BIOWSP_RAW    downloaded source files                     (default $BIOWSP_HOME/raw/)
  BIOWSP_RUNS   agent workspaces, one folder per run         (default $BIOWSP_HOME/runs/<RUN-ID>/)
  BIOWSP_STATE  host-side run state: budget, dev log, transcripts, scores (default $BIOWSP_HOME/state/<RUN-ID>/)

Agent workspaces must not sit inside a directory with agent instructions (e.g. a CLAUDE.md), and the agent can
never read the data, the raw files or the state.
"""
from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.environ.get("BIOWSP_HOME", Path.home() / ".biowsp")).expanduser()
DATA = Path(os.environ.get("BIOWSP_DATA", HOME / "data")).expanduser()
RAW = Path(os.environ.get("BIOWSP_RAW", HOME / "raw")).expanduser()
RUNS = Path(os.environ.get("BIOWSP_RUNS", HOME / "runs")).expanduser()
STATE = Path(os.environ.get("BIOWSP_STATE", HOME / "state")).expanduser()
