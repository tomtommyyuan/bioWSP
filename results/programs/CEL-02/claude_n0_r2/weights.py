"""Hand-written linear classifier for 7 protein-defined PBMC types from scRNA-seq.

Approach: a knowledge-based Gaussian linear discriminant (shared-variance naive Bayes).
For ~120 marker genes I wrote down, from prior knowledge of PBMC 10x 3' v3 data, the expected mean of
x = ln(1 + 1e4 * count / total) in each of the 7 classes (MU below).  From these constants the weights are
derived by the closed-form LDA rule

    logit_c = sum_g  mu_cg / s2_g * x_g  -  mu_cg^2 / (2 s2_g)  +  alpha * log(prior_c)

with a per-gene variance s2_g that grows with the gene's expression level.  Genes with no entry get weight 0.
Nothing is fitted to data.
"""
import numpy as np

CLASSES = ["B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg"]

# Expected mean log-normalised expression per class, order:
#        B     Mono   NK    CD4m  CD8n  CD4n  Treg
MU = {
    # ---- B cell lineage
    "CD79A":     [3.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
    "CD79B":     [2.6, 0.10, 0.15, 0.05, 0.05, 0.05, 0.05],
    "MS4A1":     [2.6, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03],
    "CD19":      [0.8, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
    "CD22":      [1.0, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01],
    "BANK1":     [1.5, 0.05, 0.03, 0.03, 0.03, 0.03, 0.03],
    "VPREB3":    [1.0, 0.01, 0.01, 0.02, 0.02, 0.02, 0.02],
    "TCL1A":     [2.0, 0.02, 0.02, 0.02, 0.02, 0.03, 0.02],
    "IGHM":      [3.0, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30],
    "IGHD":      [1.8, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
    "FCRLA":     [1.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
    "LINC00926": [1.0, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
    "PAX5":      [0.8, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
    "BLK":       [0.8, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
    "CD74":      [5.0, 4.8, 2.5, 2.6, 2.3, 2.3, 2.6],
    "HLA-DRA":   [4.5, 4.5, 0.8, 0.5, 0.3, 0.3, 0.6],
    # ---- CD14 monocyte
    "LYZ":       [1.0, 5.8, 0.8, 0.8, 0.8, 0.8, 0.8],
    "S100A8":    [0.6, 5.0, 0.6, 0.6, 0.6, 0.6, 0.6],
    "S100A9":    [0.8, 5.5, 0.9, 0.8, 0.8, 0.8, 0.8],
    "S100A12":   [0.05, 2.5, 0.05, 0.05, 0.05, 0.05, 0.05],
    "CD14":      [0.05, 2.3, 0.05, 0.05, 0.05, 0.05, 0.05],
    "FCN1":      [0.10, 3.5, 0.20, 0.10, 0.10, 0.10, 0.10],
    "VCAN":      [0.05, 2.8, 0.05, 0.05, 0.05, 0.05, 0.05],
    "CST3":      [0.30, 4.2, 0.40, 0.20, 0.20, 0.20, 0.20],
    "MNDA":      [0.30, 2.8, 0.30, 0.05, 0.05, 0.05, 0.05],
    "CSF3R":     [0.05, 1.8, 0.10, 0.05, 0.05, 0.05, 0.05],
    "LGALS2":    [0.05, 2.0, 0.05, 0.05, 0.05, 0.05, 0.05],
    "CTSS":      [0.60, 3.8, 1.20, 0.50, 0.40, 0.40, 0.50],
    "TYMP":      [0.30, 2.5, 0.50, 0.30, 0.20, 0.20, 0.30],
    "SERPINA1":  [0.05, 2.5, 0.05, 0.05, 0.05, 0.05, 0.05],
    "AIF1":      [0.30, 3.5, 1.00, 0.20, 0.20, 0.20, 0.20],
    "FCER1G":    [0.20, 3.3, 2.50, 0.10, 0.10, 0.10, 0.10],
    "TYROBP":    [0.20, 3.8, 3.50, 0.15, 0.15, 0.10, 0.10],
    # ---- NK / cytotoxic
    "GNLY":      [0.30, 0.40, 5.0, 0.50, 0.80, 0.20, 0.30],
    "NKG7":      [0.20, 0.50, 4.5, 0.60, 1.00, 0.20, 0.30],
    "KLRD1":     [0.05, 0.05, 2.5, 0.15, 0.40, 0.05, 0.05],
    "KLRF1":     [0.0, 0.0, 2.0, 0.02, 0.05, 0.02, 0.02],
    "PRF1":      [0.05, 0.05, 2.5, 0.20, 0.50, 0.05, 0.10],
    "GZMB":      [0.10, 0.05, 3.0, 0.10, 0.40, 0.05, 0.05],
    "GZMA":      [0.05, 0.05, 2.5, 0.50, 0.60, 0.10, 0.20],
    "FGFBP2":    [0.0, 0.0, 2.0, 0.10, 0.40, 0.02, 0.02],
    "SPON2":     [0.05, 0.05, 2.0, 0.05, 0.30, 0.02, 0.02],
    "CTSW":      [0.05, 0.05, 2.8, 0.40, 0.80, 0.10, 0.20],
    "CST7":      [0.05, 0.10, 2.5, 0.30, 0.50, 0.05, 0.10],
    "SH2D1B":    [0.0, 0.0, 1.2, 0.0, 0.02, 0.0, 0.0],
    "KLRC1":     [0.0, 0.0, 1.0, 0.0, 0.05, 0.0, 0.0],
    "NCAM1":     [0.0, 0.0, 0.8, 0.0, 0.02, 0.0, 0.0],
    "FCGR3A":    [0.05, 0.6, 2.5, 0.05, 0.20, 0.02, 0.02],
    "TRDC":      [0.0, 0.0, 1.5, 0.05, 0.20, 0.05, 0.05],
    "GZMH":      [0.0, 0.0, 1.5, 0.30, 0.60, 0.02, 0.05],
    "CCL5":      [0.10, 0.20, 3.5, 1.00, 1.50, 0.20, 0.50],
    # ---- T cell lineage
    "CD3E":      [0.10, 0.10, 0.40, 2.4, 2.3, 2.3, 2.3],
    "CD3D":      [0.10, 0.10, 0.50, 2.4, 2.4, 2.3, 2.2],
    "CD3G":      [0.05, 0.05, 0.30, 1.5, 1.5, 1.4, 1.4],
    "TRAC":      [0.10, 0.10, 0.40, 2.5, 2.5, 2.5, 2.5],
    "TRBC1":     [0.05, 0.05, 0.20, 1.8, 1.8, 1.8, 1.8],
    "TRBC2":     [0.10, 0.10, 0.50, 2.8, 2.8, 2.8, 2.8],
    "CD5":       [0.20, 0.02, 0.05, 1.2, 1.0, 1.1, 1.2],
    "CD6":       [0.05, 0.02, 0.10, 1.3, 1.2, 1.2, 1.2],
    "CD28":      [0.02, 0.02, 0.05, 1.1, 0.8, 1.0, 1.0],
    "CD27":      [0.80, 0.02, 0.10, 1.2, 1.5, 1.4, 1.3],
    "LCK":       [0.10, 0.05, 1.5, 1.8, 2.0, 1.8, 1.8],
    "CD2":       [0.10, 0.10, 1.5, 1.8, 1.6, 1.3, 1.8],
    "CD7":       [0.05, 0.05, 2.5, 1.2, 1.8, 1.3, 1.0],
    "IL7R":      [0.10, 0.20, 0.20, 2.2, 1.2, 1.8, 0.6],
    "LTB":       [2.5, 0.50, 0.80, 3.0, 2.5, 2.8, 2.8],
    # ---- CD8 vs CD4
    "CD8A":      [0.02, 0.02, 0.40, 0.05, 1.5, 0.03, 0.03],
    "CD8B":      [0.02, 0.02, 0.05, 0.05, 1.6, 0.04, 0.03],
    "CD4":       [0.02, 1.0, 0.02, 0.6, 0.05, 0.6, 0.6],
    "CD40LG":    [0.01, 0.01, 0.01, 0.7, 0.05, 0.5, 0.3],
    "LINC02446": [0.0, 0.0, 0.02, 0.02, 0.5, 0.05, 0.02],
    "CD248":     [0.0, 0.02, 0.0, 0.01, 0.6, 0.03, 0.01],
    "S100B":     [0.0, 0.0, 0.05, 0.02, 0.6, 0.02, 0.02],
    "NELL2":     [0.02, 0.0, 0.20, 0.15, 1.0, 0.20, 0.05],
    "CRTAM":     [0.0, 0.0, 0.20, 0.05, 0.4, 0.05, 0.05],
    "OXNAD1":    [0.10, 0.05, 0.10, 0.15, 0.5, 0.15, 0.10],
    # ---- naive vs memory
    "CCR7":      [1.0, 0.05, 0.05, 1.0, 1.6, 1.8, 1.0],
    "LEF1":      [0.05, 0.02, 0.10, 0.6, 1.5, 1.5, 0.8],
    "SELL":      [1.0, 0.8, 0.6, 0.8, 1.5, 1.5, 1.0],
    "TCF7":      [0.05, 0.02, 0.30, 1.3, 1.8, 1.8, 1.2],
    "PIK3IP1":   [0.5, 0.2, 0.4, 0.8, 1.5, 1.5, 0.8],
    "NOSIP":     [0.4, 0.2, 0.3, 0.6, 1.3, 1.2, 0.7],
    "MAL":       [0.05, 0.02, 0.05, 0.8, 0.6, 1.3, 0.8],
    "FHIT":      [0.10, 0.05, 0.05, 0.3, 0.6, 0.9, 0.4],
    "TSHZ2":     [0.0, 0.0, 0.0, 0.15, 0.05, 0.5, 0.2],
    "LRRN3":     [0.0, 0.0, 0.0, 0.05, 0.4, 0.4, 0.1],
    "BACH2":     [0.4, 0.05, 0.10, 0.3, 0.6, 0.6, 0.4],
    "ABLIM1":    [0.3, 0.02, 0.10, 0.3, 0.5, 0.6, 0.5],
    "SOX4":      [0.1, 0.0, 0.0, 0.05, 0.3, 0.25, 0.1],
    "S100A4":    [0.5, 3.5, 2.5, 2.8, 1.2, 1.2, 2.5],
    "ANXA1":     [0.2, 2.5, 1.5, 2.0, 0.6, 0.6, 1.5],
    "IL32":      [0.2, 0.3, 1.5, 2.8, 1.8, 1.8, 2.8],
    "ITGB1":     [0.3, 0.6, 0.6, 1.2, 0.3, 0.3, 1.0],
    "AQP3":      [0.05, 0.05, 0.05, 1.1, 0.2, 0.3, 0.6],
    "KLRB1":     [0.05, 0.05, 1.5, 1.0, 0.1, 0.1, 0.3],
    "TIMP1":     [0.4, 2.0, 0.6, 1.6, 0.8, 0.8, 1.4],
    "LGALS3":    [0.3, 2.5, 0.5, 0.6, 0.2, 0.2, 0.5],
    "S100A11":   [0.5, 3.0, 1.2, 1.6, 0.8, 0.8, 1.6],
    "CRIP1":     [0.3, 0.5, 1.5, 1.3, 0.8, 0.6, 1.3],
    "AHNAK":     [0.2, 0.3, 1.5, 1.1, 0.5, 0.5, 1.0],
    "ANXA2":     [0.1, 1.0, 0.5, 0.9, 0.3, 0.3, 0.8],
    "LMNA":      [0.05, 1.0, 0.3, 0.8, 0.2, 0.2, 0.6],
    "GZMK":      [0.0, 0.02, 0.4, 0.5, 0.15, 0.05, 0.1],
    # ---- regulatory T cells
    "FOXP3":     [0.0, 0.0, 0.0, 0.04, 0.01, 0.02, 1.1],
    "IL2RA":     [0.02, 0.02, 0.02, 0.15, 0.02, 0.05, 0.8],
    "CTLA4":     [0.02, 0.0, 0.02, 0.20, 0.03, 0.05, 0.9],
    "RTKN2":     [0.0, 0.0, 0.0, 0.03, 0.01, 0.02, 0.7],
    "IKZF2":     [0.02, 0.02, 0.20, 0.10, 0.05, 0.05, 0.6],
    "TIGIT":     [0.02, 0.02, 0.20, 0.25, 0.10, 0.05, 0.8],
    "FCRL3":     [0.05, 0.0, 0.20, 0.05, 0.02, 0.02, 0.5],
    "LAIR2":     [0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.3],
    "HACD1":     [0.0, 0.0, 0.0, 0.02, 0.01, 0.02, 0.3],
    "F5":        [0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.3],
    "LRRC32":    [0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.2],
    "TNFRSF4":   [0.0, 0.0, 0.0, 0.10, 0.02, 0.03, 0.4],
    "TNFRSF18":  [0.0, 0.0, 0.02, 0.03, 0.02, 0.02, 0.3],
    "DUSP4":     [0.05, 0.02, 0.10, 0.20, 0.05, 0.05, 0.5],
    "BATF":      [0.05, 0.05, 0.05, 0.40, 0.10, 0.15, 0.8],
    "CCR4":      [0.0, 0.01, 0.0, 0.40, 0.02, 0.10, 0.6],
    "AC133644.2": [0.0, 0.0, 0.0, 0.03, 0.0, 0.02, 0.4],
}

# Test-set class sizes given in TASK.md, used as a softened prior.
COUNTS = {"B_cell": 131, "CD14_monocyte": 519, "NK_cell": 141, "CD4_memory_T": 425,
          "CD8_naive_T": 77, "CD4_naive_T": 365, "Treg": 51}
PRIOR_WEIGHT = 0.5

# Variance model: within-class variance of a log-normalised gene grows with its expression level.
VAR_FLOOR = 0.10
VAR_SLOPE = 0.40
# Hedge for shallower sequencing than the data my estimates come from (median ~1,630 genes/cell): lowly
# expressed markers are detected less often, so the real means are probably a bit below MU.  If the true means
# are a*MU, the LDA rule (divided by a) keeps the same slopes and multiplies the quadratic bias by a.
BIAS_SCALE = 0.85
MEMORY_BONUS = 1.0


def _params():
    genes = list(MU.keys())
    mu = np.array([MU[g] for g in genes], dtype=np.float64)  # (G, 7)
    s2 = VAR_FLOOR + VAR_SLOPE * mu.max(axis=1)               # (G,)
    return genes, mu, s2


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    order = [CLASSES.index(c) for c in classes]
    genes, mu, s2 = _params()
    mu = mu[:, order]
    C, F = len(classes), len(features)
    W0 = np.zeros((C, F), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    for gi, g in enumerate(genes):
        if g not in idx:
            continue
        W0[:, idx[g]] = mu[gi] / s2[gi]
        b -= BIAS_SCALE * mu[gi] ** 2 / (2.0 * s2[gi])
    total = float(sum(COUNTS.values()))
    b += PRIOR_WEIGHT * np.log(np.array([COUNTS[c] / total for c in classes]))
    # Protein-defined CD4 memory (CD45RO+) is heterogeneous: central-memory cells (the majority) still look
    # half naive (CCR7+, SELL+, TCF7+).  Naive cells form a tight cluster, so the boundary should sit
    # closer to the naive mean than the midpoint: give memory a small constant bonus.
    b[classes.index("CD4_memory_T")] += MEMORY_BONUS
    return {"W0": W0.astype(np.float32), "b": b.astype(np.float32)}
