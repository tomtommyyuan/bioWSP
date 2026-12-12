"""Peripheral blood mononuclear cells from 10x Genomics' public datasets.

  CEL-04 pbmc8        eight FACS-sorted populations (Zheng et al. 2017, v1.1.0), one sequencing run per class;
                      800 / 400 / 800 random cells per class
  CEL-01 pbmc_cite    pbmc_10k_protein_v3, labels gated from the antibody (CITE-seq) counts; 40 / 20 / 40 per class
  CEL-02 pbmc_cite5k  5k_pbmc_protein_v3, the same gating

Inputs: x = ln(1 + 1e4 * count / total count of the cell) over all genes, stored as CSR (data, indices, indptr, shape).
"""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np

from . import fetch, raw
from ._splits import SEED, save, write_features
from ._singlecell import SPLIT, cite_labels, log1p32

PBMC_URL = "https://cf.10xgenomics.com/samples/cell-exp/1.1.0/{pop}/{pop}_filtered_gene_bc_matrices.tar.gz"
PBMC_POPS = [  # (10x dataset id, class name, sha256 of the tarball)
    ("b_cells", "B_cell", "fdc8a77c9bfc0e78c378850df5caa77cf54352c3e6f82eea8acc35032089a622"),
    ("cd14_monocytes", "CD14_monocyte", "dcdc45e252a838b46c4d3672647218602f817904fc933ae12178ba9a3fa48b99"),
    ("cd34", "CD34_progenitor", "acac2091e7d5a1aafa9eb4a28e73f976a8fa4098e8e65dfa6dce2412ab2ceee5"),
    ("cd56_nk", "NK_cell", "17765693a1a67ce4e3b069c415d348702029a13a9dbc19885433397140cb5e00"),
    ("memory_t", "CD4_memory_T", "ab3eab4328e69af91b165a6a678a9ef562efbfed6320aaf8ae6f02796980fef4"),
    ("naive_cytotoxic", "CD8_naive_T", "3f9f7d6ebca5d05f5a0a61208278c3677960aff0b7df906865633c0ddacddf0d"),
    ("naive_t", "CD4_naive_T", "e119d323cfb47294665e0fbb959ccb5c841fe0b7d8b6498522af6f08242700f0"),
    ("regulatory_t", "Treg", "158f0f78f53db4fa070fb14bf4c69b8e062e8221d28490dc5f5838b3c5e65473"),
]
PBMC_SPLIT = {"train": 800, "dev": 400, "test": 800}  # cells per class

CITE = {  # task id: (file, url prefix, description, sha256)
    "CEL-01": ("pbmc_10k_protein_v3_filtered_feature_bc_matrix.h5",
               "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/pbmc_10k_protein_v3/",
               "10x Genomics pbmc_10k_protein_v3 (one donor, one run, 3' v3 chemistry, TotalSeq-B panel of 14)",
               "6d69deb9c1868e6441996e1593fce74e5a3222bdee834bc90e1b77581991eb1e"),
    "CEL-02": ("5k_pbmc_protein_v3_filtered_feature_bc_matrix.h5",
               "https://cf.10xgenomics.com/samples/cell-exp/3.0.2/5k_pbmc_protein_v3/",
               "10x Genomics 5k_pbmc_protein_v3 (one donor, one run, 3' v3 chemistry, TotalSeq-B panel of 29)",
               "7695e6b1888bdae6f53b3a28a99f0a0cdf387d1685e330a597cdd4b5541f8abd"),
}


def prepare_pbmc8(out: Path) -> dict:
    import scipy.io
    import scipy.sparse as sp

    rng = np.random.default_rng(SEED)
    genes_ref, blocks, sources = None, {s: [] for s in PBMC_SPLIT}, {}
    for label, (pop, _, sha) in enumerate(PBMC_POPS):
        url = PBMC_URL.format(pop=pop)
        path = fetch(url, raw("pbmc", f"{pop}.tar.gz"), sha)
        sources[pop] = {"file": path.name, "sha256": sha, "url": url}
        with tarfile.open(path) as tar:
            names = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
            genes = [line.split("\t") for line in tar.extractfile(names["genes.tsv"]).read().decode().splitlines()]
            mtx = scipy.io.mmread(io.BytesIO(tar.extractfile(names["matrix.mtx"]).read()))
        if genes_ref is None:
            genes_ref = genes
        assert genes == genes_ref, f"{pop}: gene list differs from {PBMC_POPS[0][0]}"
        counts = sp.csr_matrix(mtx.T, dtype=np.float32)  # cells x genes
        total = np.asarray(counts.sum(axis=1)).ravel()
        n_need = sum(PBMC_SPLIT.values())
        assert counts.shape[0] >= n_need, f"{pop}: {counts.shape[0]} cells < {n_need}"
        pick = rng.permutation(counts.shape[0])[:n_need]
        start = 0
        for split, n in PBMC_SPLIT.items():
            idx = np.sort(pick[start:start + n]); start += n
            sub = counts[idx].multiply(1.0 / total[idx][:, None]).tocsr() * 1e4
            sub.data = log1p32(sub.data)
            blocks[split].append((sub, np.full(n, label, dtype=np.int64)))
        sources[pop]["n_cells"] = int(counts.shape[0])
        print(f"pbmc8: {pop}: {counts.shape[0]} cells, median UMIs {np.median(total):.0f}", flush=True)
    symbols, seen = [], {}
    for _, sym in genes_ref:
        seen[sym] = seen.get(sym, 0) + 1
        symbols.append(sym if seen[sym] == 1 else f"{sym}_{seen[sym]}")
    for split, parts in blocks.items():
        X = sp.vstack([p[0] for p in parts]).tocsr()
        y = np.concatenate([p[1] for p in parts])
        save(out, split, data=X.data, indices=X.indices, indptr=X.indptr, shape=np.array(X.shape), y=y)
    write_features(out, symbols)
    return {"source": "Zheng et al. 2017 (Nat Commun 8:14049), 10x Genomics FACS-sorted PBMC populations, v1.1.0",
            "raw": sources, "classes": [c for _, c, _ in PBMC_POPS], "n_genes": len(symbols),
            "n_duplicate_symbols": sum(v - 1 for v in seen.values()), "split_per_class": PBMC_SPLIT,
            "preprocessing": "x = ln(1 + 1e4 * count / total count of the cell)", "seed": SEED}


def prepare_cite(task_id: str, out: Path) -> dict:
    import h5py
    import scipy.sparse as sp

    fname_h5, url, desc, sha = CITE[task_id]
    path = fetch(url + fname_h5, raw("cite", fname_h5), sha)
    with h5py.File(path, "r") as f:
        m = f["matrix"]
        M = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:]))
        ftype = np.array([x.decode() for x in m["features"]["feature_type"][:]])
        fname = np.array([x.decode() for x in m["features"]["name"][:]])
    rna = sp.csr_matrix(M[ftype == "Gene Expression"].T, dtype=np.float32)          # cells x genes
    adt = np.asarray(M[ftype == "Antibody Capture"].todense()).T.astype(np.float64)  # cells x antibodies
    ab = [n.replace("_TotalSeqB", "") for n in fname[ftype == "Antibody Capture"]]
    real = [i for i, n in enumerate(ab) if "control" not in n]
    L = np.log1p(adt[:, real])
    y, gating = cite_labels(L - L.mean(axis=1, keepdims=True), [ab[i] for i in real])
    total = np.asarray(rna.sum(axis=1)).ravel()
    X = rna.multiply(1.0 / total[:, None]).tocsr() * 1e4
    X.data = log1p32(X.data)
    rng = np.random.default_rng(SEED)
    parts = {s: [] for s in SPLIT}
    for c in range(7):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_tr, n_dv = int(round(SPLIT["train"] * len(idx))), int(round(SPLIT["dev"] * len(idx)))
        for split, ii in (("train", idx[:n_tr]), ("dev", idx[n_tr:n_tr + n_dv]), ("test", idx[n_tr + n_dv:])):
            parts[split].append(np.sort(ii))
    counts = {}
    for split, chunks in parts.items():
        ii = np.concatenate(chunks)
        Xs = X[ii]
        save(out, split, data=Xs.data, indices=Xs.indices, indptr=Xs.indptr, shape=np.array(Xs.shape), y=y[ii])
        counts[split] = np.bincount(y[ii], minlength=7).tolist()
    symbols, seen = [], {}
    for sym in fname[ftype == "Gene Expression"]:
        seen[sym] = seen.get(sym, 0) + 1
        symbols.append(sym if seen[sym] == 1 else f"{sym}_{seen[sym]}")
    write_features(out, symbols)
    detected = np.diff(X[y >= 0].indptr)
    return {"source": desc, "n_antibodies": len(real),
            "detected_genes_p10_median_p90": np.percentile(detected, [10, 50, 90]).astype(int).tolist(),
            "raw": {"file": path.name, "sha256": sha, "url": url + fname_h5},
            "classes": list(gating["rules"]), "gating": gating, "n_cells": int(len(y)),
            "n_labeled": int((y >= 0).sum()),
            "counts_per_split": counts, "n_genes": len(symbols), "median_umis": float(np.median(total)),
            "preprocessing": "x = ln(1 + 1e4 * count / total RNA count of the cell); antibody counts are not inputs",
            "seed": SEED}


PREPARE = {"CEL-01": lambda out: prepare_cite("CEL-01", out), "CEL-02": lambda out: prepare_cite("CEL-02", out),
           "CEL-04": prepare_pbmc8}
