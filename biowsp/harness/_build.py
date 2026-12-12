"""Sandbox child: run `build(features, classes)` of WORK/weights.py under the policy.

    python -I -B _build.py WORK      (WORK holds weights.py and inputs.json; writes out.json + out.npz)
"""
import json
import os
import sys

WORK = os.path.realpath(sys.argv[1])
INPUTS = json.load(open(os.path.join(WORK, "inputs.json")))

import collections  # noqa: E402,F401  preloaded: their imports need no file access later
import functools  # noqa: E402,F401
import itertools  # noqa: E402,F401
import math  # noqa: E402,F401
import re  # noqa: E402,F401

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import _policy  # noqa: E402


def _flatten(obj, arrays, where="out"):
    """JSON structure with arrays replaced by references into `arrays` (no pickle anywhere)."""
    if isinstance(obj, dict):
        return {"__dict__": {str(k): _flatten(v, arrays, f"{where}[{k!r}]") for k, v in obj.items()}}
    if isinstance(obj, (list, tuple)):
        if obj and all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in obj):
            obj = np.asarray(obj, dtype=np.float64)
        else:
            return {"__list__": [_flatten(v, arrays, f"{where}[{i}]") for i, v in enumerate(obj)]}
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind not in "biuf":
            raise TypeError(f"{where}: arrays must be numeric, got dtype {obj.dtype}")
        key = f"a{len(arrays)}"
        arrays[key] = np.asarray(obj, dtype=np.float64)
        return {"__array__": key}
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    if obj is None or isinstance(obj, str):
        return obj
    raise TypeError(f"{where}: unsupported type {type(obj).__name__} (use numpy arrays, numbers, strings, lists, dicts)")


_policy.install(WORK)
sys.path.insert(0, WORK)
os.chdir(WORK)
import weights  # noqa: E402  the agent's module

if not callable(getattr(weights, "build", None)):
    raise SystemExit("weights.py has no function build(features, classes)")
features = INPUTS["features"]
result = weights.build(list(features) if features is not None else None, list(INPUTS["classes"]))
arrays = {}
spec = _flatten(result, arrays)
np.savez(os.path.join(WORK, "out.npz"), **arrays)
with open(os.path.join(WORK, "out.json"), "w") as f:
    json.dump(spec, f)
