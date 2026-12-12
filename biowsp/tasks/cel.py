"""CEL: single-cell transcriptomics. Which cell type, or which purified population, a cell belongs to, from its
single-cell RNA-seq profile.

The input is one number per gene, x[g] = ln(1 + 10000 * count[g] / total count of the cell), stored sparse. `build()`
must look genes up by name: `check` also builds it on a gene list with 10% of the genes removed and the rest
shuffled. The model is the dense family; the primary metric is the macro-F1 over the classes.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..families import Dense


def class_report(classes: list[str], m: dict, noun: str) -> str:
    """Dev report of a multiclass task: macro-F1, accuracy, per-class recall, precision and F1, confusion matrix."""
    lines = [f"macro-F1 {m['macro_f1']:.4f}   accuracy {m['accuracy']:.4f}   ({m['n']:,} {noun})", "",
             f"{'class':<18}{'recall':>8}{'precision':>11}{'F1':>8}"]
    for c, r, p, f in zip(classes, m["recall"], m["precision"], m["f1"]):
        lines.append(f"{c:<18}{r:>8.3f}{p:>11.3f}{f:>8.3f}")
    lines += ["", "confusion matrix (rows: true class, columns: predicted class; class indices as in classes.txt)",
              " " * 20 + "".join(f"{j:>6}" for j in range(len(classes)))]
    for i, row in enumerate(m["confusion"]):
        lines.append(f"{i} {classes[i]:<17}" + "".join(f"{v:>6}" for v in row))
    return "\n".join(lines)


class Expression(Dense):
    """Log-normalised expression of every gene (sparse CSR inputs) -> a class; also the base of the SPA tasks."""

    domain, primary, unit = "CEL", "macro_f1", "cell"
    gene_features = True
    noun = "cells"                             # the scored items, as the dev report names them
    random_genes, random_max = 1000, 3.0       # synthetic inputs: genes detected per profile, their highest level

    def load(self, split: str):
        with self.npz(split) as z:
            return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"])), z["y"]

    def synthetic(self) -> np.ndarray:
        """101 random profiles: row 0 detects nothing, every other row random genes at random levels."""
        rng, F = np.random.default_rng(1), len(self.features())
        X = np.zeros((101, F))
        for i in range(1, 101):
            X[i, rng.choice(F, self.random_genes, replace=False)] = rng.uniform(0.5, self.random_max, self.random_genes)
        return X

    def report(self, m: dict) -> str:
        return class_report(self.classes, m, self.noun)


CITE = ["B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg"]
ZHENG = ["B_cell", "CD14_monocyte", "CD34_progenitor", "NK_cell", "CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg"]
HAO_FINE = ["B_naive", "B_memory", "CD14_monocyte", "CD16_monocyte", "NK_CD56dim", "NK_CD56bright", "cDC2", "pDC",
            "CD4_naive_T", "CD4_TCM", "CD4_TEM", "Treg", "CD8_naive_T", "CD8_TEM", "MAIT", "gamma_delta_T"]
PANCREAS = ["alpha", "beta", "delta", "gamma", "acinar", "ductal", "endothelial", "stellate"]


def _task(id_, slug, title, classes):
    return type(slug, (Expression,), {"id": id_, "slug": slug, "title": title, "classes": classes})()


TASKS = [
    _task("CEL-01", "pbmc_cite", "PBMC typing (10x CITE-seq 10k)", CITE),
    _task("CEL-02", "pbmc_cite5k", "PBMC typing (10x CITE-seq 5k)", CITE),
    _task("CEL-03", "pbmc_hao", "PBMC typing (Hao, 7 populations)", CITE),
    _task("CEL-04", "pbmc8", "PBMC typing (Zheng, 8 populations)", ZHENG),
    _task("CEL-05", "pbmc_hao_fine", "PBMC typing (Hao, 16 populations)", HAO_FINE),
    _task("CEL-06", "pancreas_baron", "Pancreatic cell typing (Baron)", PANCREAS),
]
