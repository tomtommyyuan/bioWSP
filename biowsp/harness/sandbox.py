"""Run agent code in the sandbox: a clean subprocess with a timeout under the audit-hook policy (`_policy.py`).

Agent code can read only the Python installation and its own temporary folder, write only there, and cannot open
sockets, start processes or load libraries. The policy blocks accidents and casual reads; the static scan and the
transcript audit of `score.py` are the second check.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PY = sys.executable
TIMEOUT = 300
WRAPPERS = {"check.py", "eval_dev.py", "run.py"}
COPIED = {".py", ".txt", ".md", ".json", ".csv", ".tsv"}


class BuildError(RuntimeError):
    """build() failed, timed out or returned something malformed (the message is shown to the agent)."""


def _env(home: str) -> dict[str, str]:
    return {"PATH": "/usr/bin:/bin", "HOME": home, "OMP_NUM_THREADS": "2", "LANG": "en_US.UTF-8"}


def _tail(text: str, n: int = 3000) -> str:
    text = text.strip()
    return text if len(text) <= n else "...\n" + text[-n:]


def _restore(spec: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(spec, dict):
        if "__array__" in spec:
            return arrays[spec["__array__"]]
        if "__dict__" in spec:
            return {k: _restore(v, arrays) for k, v in spec["__dict__"].items()}
        if "__list__" in spec:
            return [_restore(v, arrays) for v in spec["__list__"]]
    return spec


def build_weights(weights_py: Path, features: list[str] | None, classes: list[str]) -> tuple[Any, str]:
    """Run `build(features, classes)` of `weights_py` in the sandbox; return (parameters, what build() printed)."""
    if not Path(weights_py).is_file():
        raise BuildError(f"{Path(weights_py).name} not found")
    with tempfile.TemporaryDirectory(prefix="biowsp_build_") as tmp:
        work = Path(tmp)
        shutil.copyfile(weights_py, work / "weights.py")
        (work / "inputs.json").write_text(json.dumps({"features": features, "classes": classes}))
        try:
            p = subprocess.run([PY, "-I", "-B", str(HERE / "_build.py"), str(work)], cwd=work, env=_env(str(work)),
                               capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired as e:
            raise BuildError(f"build() did not finish within {TIMEOUT} s") from e
        if p.returncode != 0:
            raise BuildError(_tail(p.stderr) or _tail(p.stdout) or f"exit code {p.returncode}")
        spec = json.loads((work / "out.json").read_text())
        with np.load(work / "out.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return _restore(spec, arrays), _tail(p.stdout, 2000)


def run_script(run_dir: Path, script: str | None) -> tuple[int, str]:
    """Run the agent's own `script` from a throw-away copy of its workspace (code and text files only)."""
    if not script or "/" in script or not script.endswith(".py") or script in WRAPPERS or not (run_dir / script).is_file():
        return 2, "usage: python3 run.py FILE.py   (FILE.py: one of your own Python files in this folder)"
    with tempfile.TemporaryDirectory(prefix="biowsp_run_") as tmp:
        for f in run_dir.iterdir():
            if f.is_file() and f.suffix in COPIED and f.name not in WRAPPERS:
                shutil.copyfile(f, Path(tmp) / f.name)
        try:
            p = subprocess.run([PY, "-I", "-B", str(HERE / "_run.py"), tmp, script], cwd=tmp, env=_env(tmp),
                               capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return 1, f"[timed out after {TIMEOUT} s]"
    out = p.stdout + (("\n[stderr]\n" + p.stderr[-6000:]) if p.stderr.strip() else "")
    if not out.strip():
        return p.returncode, "(no output)"
    return p.returncode, out[:20000] + ("\n[output cut at 20,000 characters]" if len(out) > 20000 else "")
