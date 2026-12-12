"""Task data: the splits of the paper, downloaded from Hugging Face or rebuilt from the public sources.

    biowsp download NUC-01       ->  $BIOWSP_DATA/NUC-01/{train,dev,test}.npz, features.txt, meta.json
    biowsp prepare NUC-01        ->  the same, built from the task's sources
    biowsp verify NUC-01         ->  compare the splits with checksums.json (the splits behind the paper)

Each module of this package prepares the tasks built from one family of sources and exports
`PREPARE = {task id: function(out_dir) -> meta}`. Source files are downloaded once into $BIOWSP_RAW. Some sources
need an account or a data-use agreement; the function then says what to download by hand and where to put it.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import pkgutil
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from biowsp import config

CHECKSUMS = json.loads((Path(__file__).with_name("checksums.json")).read_text())
HF_DATASET = "tomyuanyucheng/bioWSP"
# Tasks whose splits are not on Hugging Face because a source's terms do not allow sharing derived data.
NOT_HOSTED = {
    "EX-04": "its PhysioNet project names a data use agreement that does not allow sharing the data",
    "MET-03": "its source, Metabolomics Workbench study ST003662, is licensed CC BY-NC-ND 4.0",
    "MET-10": "its source, Metabolomics Workbench study ST003798, is licensed CC BY-NC-ND 4.0",
    "PRO-01": "its source, the SignalP 6.0 data set, is licensed CC BY-NC-ND 2.0 by its authors",
}


def split_digest(path: Path) -> str:
    """Content digest of one split: sha256 over every array's name, dtype, shape and bytes."""
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for key in sorted(z.files):
            a = np.ascontiguousarray(z[key])
            h.update(key.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _request(url: str, token: str | None = None) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"User-Agent": "biowsp"})
    if token:      # sent to this host only, not to a storage host it redirects to
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def fetch(url: str, dest: Path, sha256: str | None = None, attempts: int = 3, token: str | None = None) -> Path:
    """Download `url` to `dest` once (and check its sha256 when given)."""
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(_request(url, token), timeout=300) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == attempts - 1 or (isinstance(e, urllib.error.HTTPError) and e.code < 500):
                    raise
                time.sleep(5 * (attempt + 1))
        if sha256 and sha256_file(tmp) != sha256:
            tmp.unlink()
            raise ValueError(f"{url}: the download differs from the published file (sha256 {sha256[:12]}...)")
        tmp.rename(dest)
    elif sha256 and sha256_file(dest) != sha256:
        raise ValueError(f"{dest}: sha256 differs from the published file ({sha256[:12]}...); delete it and "
                         f"download it again")
    return dest


def raw(*parts: str) -> Path:
    """A path under $BIOWSP_RAW."""
    return config.RAW.joinpath(*parts)


def _hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    path = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "token"
    return path.read_text().strip() if path.exists() else None


def _git_blob(path: Path) -> str:
    content = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def download(task) -> None:
    """Fetch the splits of `task` from the Hugging Face dataset into $BIOWSP_DATA/<ID>/."""
    if task.id in NOT_HOSTED:
        raise SystemExit(f"{task.id} is not on Hugging Face ({NOT_HOSTED[task.id]}): biowsp prepare {task.id}")
    token = _hf_token()
    try:
        url = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main/{task.id}"
        with urllib.request.urlopen(_request(url, token), timeout=60) as r:
            files = json.load(r)
        for f in files:
            dest = config.DATA / task.id / f["path"].rsplit("/", 1)[-1]
            if dest.exists():       # downloaded or prepared before; verify() compares the content
                continue
            lfs = f.get("lfs")
            fetch(f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main/{f['path']}", dest,
                  sha256=lfs["oid"] if lfs else None, token=token)
            if not lfs and _git_blob(dest) != f["oid"]:
                dest.unlink()
                raise ValueError(f"{dest}: differs from the published file; download it again")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise SystemExit(f"The BioWSP data are gated: accept the terms at https://huggingface.co/datasets/"
                             f"{HF_DATASET}, then set HF_TOKEN (or log in with `hf auth login`).") from None
        raise


MISSING: dict[str, str] = {}      # module -> the import error of a module whose dependencies are not installed


def preparers() -> dict:
    """{task id: preparation function}, from every module of this package that imports."""
    out = {}
    for m in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if m.name.startswith("_"):
            continue
        try:
            module = importlib.import_module(f"{__name__}.{m.name}")
        except ImportError as e:
            MISSING[m.name] = str(e)
            continue
        for tid, fn in getattr(module, "PREPARE", {}).items():
            assert tid not in out, f"{tid} is prepared by two modules"
            out[tid] = fn
    return out


def prepare(task) -> dict:
    found = preparers()
    if task.id not in found:
        raise SystemExit(f"{task.id}: its preparation needs a package that is not installed "
                         f"(pip install -e '.[data]'): " + "; ".join(f"{k}: {v}" for k, v in MISSING.items()))
    out = config.DATA / task.id
    out.mkdir(parents=True, exist_ok=True)
    meta = found[task.id](out)
    if meta is not None:
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return meta


def verify(task) -> list[str]:
    """Differences between the prepared splits of `task` and the published checksums (empty: identical)."""
    want, d, problems = CHECKSUMS[task.id], config.DATA / task.id, []
    for split, digest in want["splits"].items():
        p = d / f"{split}.npz"
        if not p.exists():
            problems.append(f"{split}.npz missing")
        elif split_digest(p) != digest:
            problems.append(f"{split}.npz differs")
    if want.get("features") and (not (d / "features.txt").exists() or sha256_file(d / "features.txt") != want["features"]):
        problems.append("features.txt differs")
    return problems
