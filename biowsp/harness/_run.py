"""Sandbox child: run one of the agent's own scripts under the policy.

    python -I -B _run.py WORK SCRIPT      (WORK is a throw-away copy of the workspace: code and text only)
"""
import os
import runpy
import sys

WORK, SCRIPT = os.path.realpath(sys.argv[1]), sys.argv[2]

import collections  # noqa: E402,F401  preloaded before the policy
import functools  # noqa: E402,F401
import itertools  # noqa: E402,F401
import json  # noqa: E402,F401
import math  # noqa: E402,F401
import re  # noqa: E402,F401

import numpy as np  # noqa: E402,F401

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import _policy  # noqa: E402

_policy.install(WORK)
sys.path.insert(0, WORK)
os.chdir(WORK)
sys.argv = [SCRIPT]
runpy.run_path(os.path.join(WORK, SCRIPT), run_name="__main__")
