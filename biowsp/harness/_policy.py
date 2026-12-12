"""Audit-hook policy of the sandbox (a standalone module: the sandbox child imports it by path).

After `install(work)` the process may read only the Python installation and WORK, write only inside WORK, and may
not open sockets, start processes or load libraries through ctypes.
"""
import os
import sys

import numpy as np

WORK = None
_ROOTS = tuple(sorted({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix,
                                                      os.path.dirname(os.path.dirname(np.__file__)))}))
_DEV_OK = {"/dev/null", "/dev/urandom", "/dev/random"}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_READ_EVENTS = {"os.listdir", "os.scandir", "glob.glob", "os.chdir"}
_WRITE_EVENTS = {"os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.replace", "os.truncate", "os.chmod",
                 "os.symlink", "os.link", "shutil.rmtree", "shutil.copyfile", "shutil.move"}
_DENIED = ("socket.", "subprocess.", "ctypes.", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.system",
           "os.kill", "os.killpg", "pty.", "urllib.", "webbrowser.", "ftplib.", "http.", "smtplib.")


def _inside(path, root):
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _allowed(path, write):
    if isinstance(path, int):
        return True
    p = os.path.realpath(os.fsdecode(path))
    if p in _DEV_OK:
        return not write or p == "/dev/null"
    if write:
        return _inside(p, WORK)
    return any(_inside(p, r) for r in _ROOTS)


def _hook(event, args):
    if event == "open":
        path, mode, flags = args
        write = bool(mode and any(c in mode for c in "wax+")) or bool(isinstance(flags, int) and flags & _WRITE_FLAGS)
        if path is not None and not _allowed(path, write):
            raise PermissionError(f"sandbox: open({path!r}) is not allowed in the sandbox")
    elif event in _READ_EVENTS or event in _WRITE_EVENTS:
        path = args[0] if args and args[0] is not None else "."
        if not isinstance(path, int) and not _allowed(path, event in _WRITE_EVENTS):
            raise PermissionError(f"sandbox: {event}({path!r}) is not allowed in the sandbox")
    elif event.startswith(_DENIED):
        raise PermissionError(f"sandbox: {event} is not allowed in the sandbox")


def install(work):
    """Install the policy for the work directory `work` (cannot be undone)."""
    global WORK, _ROOTS
    WORK = os.path.realpath(work)
    _ROOTS = tuple(sorted(set(_ROOTS) | {WORK}))
    sys.addaudithook(_hook)
