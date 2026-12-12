"""CEL-06 pancreas_baron: human pancreatic islet cells (Baron et al. 2016, GEO GSE84133; four donors, inDrop UMI
counts).

Labels are the authors' assigned clusters mapped to 8 classes (both stellate states merged; other clusters left out).
x = ln(1 + 1e4 * count / total count of the cell) over all genes; 40 / 20 / 40 random cells within each class.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import fetch, raw
from ._splits import SEED, record, split_per_class
from ._singlecell import SPLIT, lognorm, save_sparse, unique_symbols

GEO = "https://ftp.ncbi.nlm.nih.gov/geo"
CLASSES = ["alpha", "beta", "delta", "gamma", "acinar", "ductal", "endothelial", "stellate"]
LABELS = {"alpha": "alpha", "beta": "beta", "delta": "delta", "gamma": "gamma", "acinar": "acinar",
          "ductal": "ductal", "endothelial": "endothelial", "activated_stellate": "stellate",
          "quiescent_stellate": "stellate"}  # the dataset's own label -> class; every other label is left out
BARON = [  # (GEO sample, donor, sha256)
    ("GSM2230757", "human1", "6fdee6c7f0c2c3098f851c761d7fafa4f9a359af200703258f7fda255ddd3e69"),
    ("GSM2230758", "human2", "376bbea51a35096b56e3e30b36e33b8a43ead9abcf5c5c87b4fcbfd04e76d5d7"),
    ("GSM2230759", "human3", "187c77c0914043e2d56253a634b8cad5194ef87a64109e4f824df303ff5c215f"),
    ("GSM2230760", "human4", "fd54cc3d83e213ac473632b2b938f608d48378c48fb1e0d0f7919cf2efa41e86"),
]


def read_baron():
    """Four human donors, cells x genes CSVs with the authors' assigned_cluster."""
    import pandas as pd
    import scipy.sparse as sp

    blocks, labels, donors, sources, genes = [], [], [], [], None
    for gsm, donor, sha in BARON:
        name = f"{gsm}_{donor}_umifm_counts.csv.gz"
        url = f"{GEO}/samples/GSM2230nnn/{gsm}/suppl/{name}"
        path = fetch(url, raw("pancreas", "baron", name), sha)
        sources.append(record(path, url, sha))
        df = pd.read_csv(path, index_col=0)
        g = list(df.columns[2:])
        assert genes is None or g == genes, f"{donor}: gene columns differ"
        genes = g
        blocks.append(sp.csr_matrix(df.iloc[:, 2:].to_numpy(np.float32)))
        labels += df["assigned_cluster"].astype(str).tolist()
        donors += [donor] * len(df)
    return sp.vstack(blocks).tocsr(), genes, np.array(labels), np.array(donors), sources, \
        {"values": "UMI counts (inDrop)", "labels": "assigned_cluster of the GEO tables (the authors' clusters)"}


def prepare_pancreas_baron(out: Path) -> dict:
    V, genes, labels, donors, sources, info = read_baron()
    y = np.array([CLASSES.index(LABELS[l]) if l in LABELS else -1 for l in labels], dtype=np.int64)
    X, total = lognorm(V)
    symbols, n_dup = unique_symbols(genes)
    parts = split_per_class(y, len(CLASSES), SPLIT, np.random.default_rng(SEED))
    counts = save_sparse(out, X, y, symbols, parts, len(CLASSES))
    detected = np.diff(X[y >= 0].indptr)
    left_out = dict(zip(*np.unique(labels[y < 0], return_counts=True)))
    donor_class = {d: np.bincount(y[(donors == d) & (y >= 0)], minlength=len(CLASSES)).tolist()
                   for d in np.unique(donors[y >= 0])}
    return {"source": "pancreas_baron", "raw": sources, **info, "classes": CLASSES, "label_map": LABELS,
            "left_out_labels": {str(k): int(v) for k, v in left_out.items()}, "n_cells": int(len(y)),
            "n_labeled": int((y >= 0).sum()), "counts_per_split": counts, "split": SPLIT,
            "donor_class_counts": donor_class, "n_genes": len(symbols), "n_duplicate_symbols": n_dup,
            "detected_genes_p10_median_p90": np.percentile(detected, [10, 50, 90]).astype(int).tolist(),
            "median_total": float(np.median(total[y >= 0])),
            "preprocessing": "x = ln(1 + 1e4 * v / sum of v over the cell's genes), v = " + info["values"],
            "seed": SEED}


PREPARE = {"CEL-06": prepare_pancreas_baron}
