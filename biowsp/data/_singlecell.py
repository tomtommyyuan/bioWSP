"""Helpers shared by the single-cell and spatial expression tasks: log-normalization, gene symbols, protein gating."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._splits import save, write_features

SPLIT = {"train": 0.4, "dev": 0.2, "test": 0.4}  # fractions per class
TREG_CD25 = 0.0  # CD25 CLR above this (stricter than its weak mixture cut) and CD127 negative
# Within CD4 T cells of the 10k PBMC data: the share at or below its CD25 mixture cut, and the share at or below CLR 0.0
# (used only where the CD25 mixture split is degenerate)
CD25_QUANTILES = (0.7179, 0.8523)


def log1p32(a: np.ndarray) -> np.ndarray:
    """log1p computed in float64, rounded to float32 (numpy's float32 log1p differs between platforms in the last
    bit; the float64 route gives the same result everywhere)."""
    return np.log1p(np.asarray(a, dtype=np.float64)).astype(np.float32)


def unique_symbols(names) -> tuple[list[str], int]:
    """A repeated symbol gets the suffix _2, _3, ...; returns (symbols, number of repeats)."""
    out, seen = [], {}
    for s in names:
        seen[s] = seen.get(s, 0) + 1
        out.append(s if seen[s] == 1 else f"{s}_{seen[s]}")
    return out, sum(v - 1 for v in seen.values())


def lognorm(V):
    """(X, total): x = ln(1 + 1e4 * v / sum of v over the cell's genes), float32 CSR (v = counts or RPKM)."""
    import scipy.sparse as sp

    V = sp.csr_matrix(V, dtype=np.float64)
    total = np.asarray(V.sum(axis=1)).ravel()
    inv = np.divide(1.0, total, out=np.zeros_like(total), where=total > 0)
    X = sp.csr_matrix(V.multiply(inv[:, None]) * 1e4)
    X.data = log1p32(X.data)
    X = sp.csr_matrix(X, dtype=np.float32)
    X.eliminate_zeros()
    return X, total


def save_sparse(out: Path, X, y: np.ndarray, symbols: list[str], parts: dict, n_classes: int) -> dict:
    """Write the CSR parts and labels of every split and features.txt; return the class counts per split."""
    counts = {}
    for split, ii in parts.items():
        Xs = X[ii]
        save(out, split, data=Xs.data, indices=Xs.indices, indptr=Xs.indptr, shape=np.array(Xs.shape), y=y[ii])
        counts[split] = np.bincount(y[ii], minlength=n_classes).tolist()
    write_features(out, symbols)
    return counts


def read_mtx_gz(path: Path):
    """A gzipped MatrixMarket file (features x cells, integer counts) as a cells x features CSR matrix (read with
    pandas' C parser, which is much faster than scipy.io.mmread for hundreds of millions of entries)."""
    import gzip

    import pandas as pd
    import scipy.sparse as sp

    skip = 0
    with gzip.open(path, "rt") as f:
        for line in f:
            skip += 1
            if not line.startswith("%"):
                nr, nc, nnz = map(int, line.split())
                break
    df = pd.read_csv(path, sep=" ", header=None, skiprows=skip, dtype={0: np.int32, 1: np.int32, 2: np.float32},
                     engine="c")
    assert len(df) == nnz
    return sp.csr_matrix((df[2].to_numpy(), (df[1].to_numpy() - 1, df[0].to_numpy() - 1)), shape=(nc, nr))


def cite_labels(clr: np.ndarray, names: list[str]) -> tuple[np.ndarray, dict]:
    """Protein-defined classes from antibody (ADT) levels: per-cell CLR, a 2-component Gaussian mixture per antibody
    for its positive/negative cut. -1 = in no class (never in several)."""
    from sklearn.mixture import GaussianMixture

    cut = {}
    for j, n in enumerate(names):
        g = GaussianMixture(2, random_state=0).fit(clr[:, j:j + 1])
        hi = int(np.argmax(g.means_.ravel()))
        grid = np.linspace(clr[:, j].min(), clr[:, j].max(), 2000)[:, None]
        cut[n] = float(grid[np.argmax(g.predict_proba(grid)[:, hi] > 0.5), 0])
    v = {n: clr[:, j] for j, n in enumerate(names)}
    pos = {n: v[n] > cut[n] for n in names}
    T = pos["CD3"] & ~pos["CD19"] & ~pos["CD14"]
    cd4T, cd8T = T & pos["CD4"] & ~pos["CD8a"], T & pos["CD8a"] & ~pos["CD4"]
    naive, memory = pos["CD45RA"] & ~pos["CD45RO"], pos["CD45RO"] & ~pos["CD45RA"]
    cd25_neg_cut, treg_cut, cd25_note = cut["CD25"], TREG_CD25, "mixture cut; Treg CLR > 0.0"
    if not 0.05 < pos["CD25"].mean() < 0.95:  # CD25 is not bimodal in this panel: the mixture split is degenerate.
        # Set both CD25 gates at the quantiles, within CD4 T cells, that the 10k dataset's gates have there.
        q_neg, q_treg = CD25_QUANTILES
        cd25_neg_cut = float(np.quantile(v["CD25"][cd4T], q_neg))
        treg_cut = float(np.quantile(v["CD25"][cd4T], q_treg))
        cut["CD25"] = cd25_neg_cut
        cd25_note = (f"mixture degenerate; CD4 T quantiles {q_neg:.3f} (negative) and {q_treg:.3f} (Treg) as in the "
                     "10k data")
    treg = cd4T & (v["CD25"] > treg_cut) & ~pos["CD127"]
    rules = {  # class: (mask, rule as text)
        "B_cell": (pos["CD19"] & ~pos["CD3"] & ~pos["CD14"] & ~pos["CD56"], "CD19+ CD3- CD14- CD56-"),
        "CD14_monocyte": (pos["CD14"] & ~pos["CD3"] & ~pos["CD19"] & ~pos["CD56"], "CD14+ CD3- CD19- CD56-"),
        "NK_cell": (pos["CD56"] & ~pos["CD3"] & ~pos["CD19"] & ~pos["CD14"], "CD56+ CD3- CD19- CD14-"),
        "CD4_memory_T": (cd4T & memory & ~treg, "CD3+ CD19- CD14- CD4+ CD8- CD45RO+ CD45RA-, not Treg"),
        "CD8_naive_T": (cd8T & naive, "CD3+ CD19- CD14- CD8+ CD4- CD45RA+ CD45RO-"),
        "CD4_naive_T": (cd4T & naive & ~(v["CD25"] > cd25_neg_cut), "CD3+ CD19- CD14- CD4+ CD8- CD45RA+ CD45RO- CD25-"),
        "Treg": (treg, "CD3+ CD19- CD14- CD4+ CD8- CD25 high CD127-" if treg_cut != TREG_CD25
                 else f"CD3+ CD19- CD14- CD4+ CD8- CD25 high (CLR > {TREG_CD25}) CD127-"),
    }
    A = np.stack([m for m, _ in rules.values()], axis=1)
    assert (A.sum(axis=1) <= 1).all()
    y = np.where(A.sum(axis=1) == 1, np.argmax(A, axis=1), -1)
    return y, {"cuts": cut, "cd25": cd25_note, "treg_cd25_cut": treg_cut,
               "rules": {k: r for k, (_, r) in rules.items()}}
