"""PBMC CITE-seq of Hao et al. 2021 (Cell 184:3573; GEO GSE164378, the 3' data: 8 volunteers x 3 time points, RNA and
228 antibodies).

  CEL-03 pbmc_hao       7 classes gated on the antibody CLRs (clones of one antigen averaged), as for CEL-01; the
                        authors' WNN doublets are left out
  CEL-05 pbmc_hao_fine  16 classes from the authors' WNN annotation celltype.l2

Both: split by donor (P1-P4 train, P5-P6 dev, P7-P8 test), then a class-stratified random subsample of 20,000 / 6,000 /
12,000 labelled cells. x = ln(1 + 1e4 * count / total RNA count of the cell) over all genes, CSR.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fetch, raw
from ._splits import SEED
from ._singlecell import cite_labels, lognorm, read_mtx_gz, save_sparse, unique_symbols

SAMPLES = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM5008nnn"
SERIES = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164378/suppl"
FILES = {  # file: sha256
    "GSM5008737_RNA_3P-barcodes.tsv.gz": "aae8e3ab848d9b80a3c52bde969e81c6696db2c778e9747603d0c24e6a86cee2",
    "GSM5008737_RNA_3P-features.tsv.gz": "9f3a435942cab5fa1bf41aac342d17ec4818d8c20139b5bcb3713cdedfdee7d1",
    "GSM5008737_RNA_3P-matrix.mtx.gz": "0ecba0d5463c9ecf53b1f191a4c1629cee02c99741d5e442ef3a2154b3ab0af4",
    "GSM5008738_ADT_3P-barcodes.tsv.gz": "aae8e3ab848d9b80a3c52bde969e81c6696db2c778e9747603d0c24e6a86cee2",
    "GSM5008738_ADT_3P-features.tsv.gz": "9b45aa53f6db161838ff2e3b8fe012fa6d62c87f8b8df44a1035fe1fa281939b",
    "GSM5008738_ADT_3P-matrix.mtx.gz": "56cf1f5332fe1857a46c95f1a35a0fa1870551dde3c1430f29b796f7272893b7",
    "GSE164378_sc.meta.data_3P.csv.gz": "eaf9acf53cf24c86ebf6228ebef4f0bf682c5ea8c7018a3aa42a386a28f232ab",
}
SPLIT_DONORS = {"train": ("P1", "P2", "P3", "P4"), "dev": ("P5", "P6"), "test": ("P7", "P8")}
SIZE = {"train": 20_000, "dev": 6_000, "test": 12_000}  # labelled cells per split, class-stratified subsample
CLONES = {"CD3": ("CD3-1", "CD3-2"), "CD4": ("CD4-1", "CD4-2"), "CD56": ("CD56-1", "CD56-2")}  # mean of clone CLRs
L2_AGREEMENT = {"B naive": "B_cell", "B intermediate": "B_cell", "B memory": "B_cell", "CD14 Mono": "CD14_monocyte",
                "NK": "NK_cell", "NK_CD56bright": "NK_cell", "CD4 Naive": "CD4_naive_T", "CD4 TCM": "CD4_memory_T",
                "CD4 TEM": "CD4_memory_T", "CD8 Naive": "CD8_naive_T", "Treg": "Treg"}  # celltype.l2 -> gated class
FINE = {  # the authors' celltype.l2 populations -> class (the rest left out)
    "B naive": "B_naive", "B intermediate": "B_memory", "B memory": "B_memory", "CD14 Mono": "CD14_monocyte",
    "CD16 Mono": "CD16_monocyte", "NK": "NK_CD56dim", "NK_CD56bright": "NK_CD56bright", "cDC2": "cDC2", "pDC": "pDC",
    "CD4 Naive": "CD4_naive_T", "CD4 TCM": "CD4_TCM", "CD4 TEM": "CD4_TEM", "Treg": "Treg", "CD8 Naive": "CD8_naive_T",
    "CD8 TEM": "CD8_TEM", "MAIT": "MAIT", "gdT": "gamma_delta_T"}
FINE_CLASSES = ["B_naive", "B_memory", "CD14_monocyte", "CD16_monocyte", "NK_CD56dim", "NK_CD56bright", "cDC2",
                "pDC", "CD4_naive_T", "CD4_TCM", "CD4_TEM", "Treg", "CD8_naive_T", "CD8_TEM", "MAIT",
                "gamma_delta_T"]


def _url(name: str) -> str:
    return f"{SERIES}/{name}" if name.startswith("GSE") else f"{SAMPLES}/{name.split('_')[0]}/suppl/{name}"


def _file(name: str) -> Path:
    return fetch(_url(name), raw("hao", name), FILES[name])


def _record(name: str) -> dict:
    return {"file": f"hao/{name}", "sha256": FILES[name], "url": _url(name)}


def _donor_subsample(y: np.ndarray, donor: np.ndarray, n_classes: int, rng) -> tuple[dict, dict]:
    """Per split: the labelled cells of its donors, then per class round(SIZE / pool * class size) random cells."""
    parts, pool = {}, {}
    for split, ds in SPLIT_DONORS.items():
        idx = np.flatnonzero(np.isin(donor, ds) & (y >= 0))
        pool[split] = np.bincount(y[idx], minlength=n_classes).tolist()
        frac = SIZE[split] / len(idx)
        pick = []
        for c in range(n_classes):
            ic = rng.permutation(idx[y[idx] == c])
            pick.append(np.sort(ic[: int(round(frac * len(ic)))]))
        parts[split] = np.concatenate(pick)
    return parts, pool


def prepare_hao(out: Path) -> dict:
    import gzip

    import pandas as pd

    rna_bc = [l.strip() for l in gzip.open(_file("GSM5008737_RNA_3P-barcodes.tsv.gz"), "rt")]
    adt_bc = [l.strip() for l in gzip.open(_file("GSM5008738_ADT_3P-barcodes.tsv.gz"), "rt")]
    assert rna_bc == adt_bc
    genes = [l.split("\t")[0] for l in gzip.open(_file("GSM5008737_RNA_3P-features.tsv.gz"), "rt")]
    abs_ = [l.split("\t")[0] for l in gzip.open(_file("GSM5008738_ADT_3P-features.tsv.gz"), "rt")]
    meta = pd.read_csv(_file("GSE164378_sc.meta.data_3P.csv.gz"), index_col=0).reindex(rna_bc)
    assert meta["donor"].notna().all()
    adt = np.asarray(read_mtx_gz(_file("GSM5008738_ADT_3P-matrix.mtx.gz")).todense(), dtype=np.float64)
    real = [i for i, n in enumerate(abs_) if "IgG" not in n]          # four isotype controls left out
    L = np.log1p(adt[:, real])
    clr = L - L.mean(axis=1, keepdims=True)
    col = {abs_[i]: j for j, i in enumerate(real)}
    names = ["CD3", "CD19", "CD14", "CD56", "CD4", "CD8a", "CD45RA", "CD45RO", "CD25", "CD127"]
    G = np.stack([clr[:, [col[c] for c in CLONES[n]]].mean(axis=1) if n in CLONES else clr[:, col[n]]
                  for n in names], axis=1)
    y, gating = cite_labels(G, names)
    doublet = (meta["celltype.l2"] == "Doublet").to_numpy()
    y = np.where(doublet, -1, y)
    classes = list(gating["rules"])
    l2 = meta["celltype.l2"].astype(str).to_numpy()
    agree = {c: float(np.mean([L2_AGREEMENT.get(v) == c for v in l2[y == k]])) for k, c in enumerate(classes)}
    agreement = {"overall": float(np.mean([L2_AGREEMENT.get(v) == classes[k] for v, k in zip(l2[y >= 0], y[y >= 0])])),
                 "per_class": agree,
                 "l2_of_gated": {c: {str(a): int(b) for a, b in pd.Series(l2[y == k]).value_counts().head(5).items()}
                                 for k, c in enumerate(classes)}}
    X, total = lognorm(read_mtx_gz(_file("GSM5008737_RNA_3P-matrix.mtx.gz")))
    donor = meta["donor"].astype(str).to_numpy()
    parts, pool = _donor_subsample(y, donor, 7, np.random.default_rng(SEED))
    symbols, n_dup = unique_symbols(genes)
    counts = save_sparse(out, X, y, symbols, parts, 7)
    detected = np.diff(X[np.concatenate(list(parts.values()))].indptr)
    return {"source": "Hao et al. 2021 (Cell 184:3573), GSE164378, 10x 3' CITE-seq, 228 TotalSeq-A antibodies",
            "raw": [_record(f) for f in FILES], "n_antibodies": len(real), "antibody_clones_averaged": CLONES,
            "classes": classes, "gating": gating, "n_cells": int(len(y)), "n_doublets_left_out": int(doublet.sum()),
            "n_labeled": int((y >= 0).sum()), "celltype_l2_agreement": agreement,
            "split_donors": SPLIT_DONORS, "labelled_pool_per_split": pool, "subsample": SIZE,
            "counts_per_split": counts, "n_genes": len(symbols), "n_duplicate_symbols": n_dup,
            "detected_genes_p10_median_p90": np.percentile(detected, [10, 50, 90]).astype(int).tolist(),
            "median_umis": float(np.median(total[y >= 0])),
            "time_points": sorted(meta["time"].astype(str).unique().tolist()),
            "preprocessing": "x = ln(1 + 1e4 * count / total RNA count of the cell); antibody counts are not inputs",
            "seed": SEED}


def prepare_hao_fine(out: Path) -> dict:
    import gzip

    import pandas as pd

    rna_bc = [l.strip() for l in gzip.open(_file("GSM5008737_RNA_3P-barcodes.tsv.gz"), "rt")]
    genes = [l.split("\t")[0] for l in gzip.open(_file("GSM5008737_RNA_3P-features.tsv.gz"), "rt")]
    meta = pd.read_csv(_file("GSE164378_sc.meta.data_3P.csv.gz"), index_col=0).reindex(rna_bc)
    l2 = meta["celltype.l2"].astype(str).to_numpy()
    y = np.array([FINE_CLASSES.index(FINE[v]) if v in FINE else -1 for v in l2], dtype=np.int64)
    X, total = lognorm(read_mtx_gz(_file("GSM5008737_RNA_3P-matrix.mtx.gz")))
    rng = np.random.default_rng(SEED)
    donor = meta["donor"].astype(str).to_numpy()
    K = len(FINE_CLASSES)
    parts, pool = {}, {}
    for split, ds in SPLIT_DONORS.items():
        idx = np.flatnonzero(np.isin(donor, ds) & (y >= 0))
        pool[split] = np.bincount(y[idx], minlength=K).tolist()
        frac = SIZE[split] / len(idx)
        parts[split] = np.concatenate([
            np.sort(rng.permutation(idx[y[idx] == c])[: int(round(frac * (y[idx] == c).sum()))])
            for c in range(K)])
    symbols, n_dup = unique_symbols(genes)
    counts = save_sparse(out, X, y, symbols, parts, K)
    detected = np.diff(X[np.concatenate(list(parts.values()))].indptr)
    left = pd.Series(l2[y < 0]).value_counts()
    return {"source": "Hao et al. 2021 (Cell 184:3573), GSE164378, 10x 3' CITE-seq; labels: the authors' celltype.l2 "
                      "(weighted-nearest-neighbour clustering of RNA and 228 antibodies)",
            "raw": [_record("GSM5008737_RNA_3P-matrix.mtx.gz"), _record("GSE164378_sc.meta.data_3P.csv.gz")],
            "classes": FINE_CLASSES, "label_map": FINE,
            "left_out_l2": {str(k): int(v) for k, v in left.items()}, "n_cells": int(len(y)),
            "n_labeled": int((y >= 0).sum()), "split_donors": SPLIT_DONORS, "labelled_pool_per_split": pool,
            "subsample": SIZE, "counts_per_split": counts, "n_genes": len(symbols), "n_duplicate_symbols": n_dup,
            "detected_genes_p10_median_p90": np.percentile(detected, [10, 50, 90]).astype(int).tolist(),
            "preprocessing": "x = ln(1 + 1e4 * count / total RNA count of the cell)", "seed": SEED}


PREPARE = {"CEL-03": prepare_hao, "CEL-05": prepare_hao_fine}
