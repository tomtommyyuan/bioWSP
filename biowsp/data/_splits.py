"""Small helpers shared by several preparation modules: writing splits and the two stratified split rules."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import raw, sha256_file

SEED = 0
SCRIPTS = Path(__file__).resolve().parent / "scripts"


def save(out: Path, split: str, **arrays) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{split}.npz", **arrays)


def write_features(out: Path, names) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "features.txt").write_text("\n".join(names) + "\n")


def record(path: Path, url: str | None = None, sha256: str | None = None) -> dict:
    """{file (relative to the raw folder), sha256, url} of one downloaded source file."""
    rec = {"file": str(Path(path).relative_to(raw())), "sha256": sha256 or sha256_file(path)}
    if url:
        rec["url"] = url
    return rec


def split_per_class(y: np.ndarray, n_classes: int, fractions: dict, rng) -> dict[str, np.ndarray]:
    """Stratified random split by fractions per class; items with y = -1 are left out. Per class (in class order):
    train = round(f_train * n), dev = round(f_dev * n), test = the rest. Each split is the concatenation of the
    per-class blocks, each block sorted."""
    parts = {s: [] for s in fractions}
    for c in range(n_classes):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_tr, n_dv = int(round(fractions["train"] * len(idx))), int(round(fractions["dev"] * len(idx)))
        for split, ii in (("train", idx[:n_tr]), ("dev", idx[n_tr:n_tr + n_dv]), ("test", idx[n_tr + n_dv:])):
            parts[split].append(np.sort(ii))
    return {s: np.concatenate(v) for s, v in parts.items()}


def split_sorted(y: np.ndarray, fractions: dict, rng) -> dict[str, np.ndarray]:
    """Stratified random split by fractions per class (classes 0..max(y)); the last split takes the rest of each
    class. Items must already be in a fixed order; each split's indices come back sorted."""
    names = list(fractions)
    parts = {s: [] for s in names}
    for c in range(int(y.max()) + 1):
        idx = rng.permutation(np.flatnonzero(y == c))
        start = 0
        for k, s in enumerate(names):
            n = len(idx) - start if k == len(names) - 1 else int(round(fractions[s] * len(idx)))
            parts[s].append(np.sort(idx[start:start + n]))
            start += n
    return {s: np.sort(np.concatenate(v)) for s, v in parts.items()}


def rscript(script: str, *args: str) -> None:
    """Run one of the R scripts in scripts/ (needs R and the Bioconductor packages the script names)."""
    exe = shutil.which("Rscript")
    if exe is None:
        raise RuntimeError(f"this source is read with R: install R and the Bioconductor packages listed at the top of "
                           f"{SCRIPTS / script}, then run the preparation again")
    subprocess.run([exe, str(SCRIPTS / script), *map(str, args)], check=True)
