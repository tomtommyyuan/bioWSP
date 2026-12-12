"""Hand-written cortical-layer classifier for Visium DLPFC spots (no training, no data).

Idea
----
1. Genes are grouped into biologically motivated modules (myelin / oligodendrocyte, general neuronal,
   GFAP-type astrocyte of glia limitans and white matter, pia/leptomeninges, and layer-specific
   excitatory-neuron markers).
2. For every gene I write a guessed "low" and "high" mean log-normalised expression (ln(1+CP10k)),
   and every module has a depth template: the expected fraction of the low->high range reached in
   each class L1..L6, WM.  A module score is a noise-weighted mean of (x - lo) / (hi - lo) over its
   genes, so its expected value in class c is template[c].
3. The classifier is a nearest-centroid / Gaussian naive-Bayes rule in module space:
       logit_c = sum_m (T_m[c] * s_m - T_m[c]^2 / 2) / sigma_m^2 + log prior_c
   which is linear in x, so it is folded exactly into W0 and b.
4. One-sided evidence (meninges at the pial surface, which only some L1 spots contain) goes through
   a small ReLU hidden layer.
"""
import numpy as np

CLASSES = ["L1", "L2", "L3", "L4", "L5", "L6", "WM"]

# ----------------------------------------------------------------------------------------------
# Depth templates (fraction of each gene's lo->hi range expected in L1, L2, L3, L4, L5, L6, WM)
# ----------------------------------------------------------------------------------------------
T = {
    # myelin rises with depth: very low in L2/L3, moderate in L5, high in L6, maximal in WM
    "MY":   [0.18, 0.00, 0.06, 0.16, 0.32, 0.55, 1.00],
    # pan-neuronal / synaptic transcripts: grey matter high, L1 neuropil lower, WM low
    "NEU":  [0.45, 0.92, 1.00, 1.00, 0.95, 0.85, 0.12],
    # GFAP-type (interlaminar / fibrous) astrocytes: glia limitans in L1, white matter
    "AST":  [1.00, 0.35, 0.15, 0.10, 0.10, 0.15, 0.55],
    # leptomeninges / pia (only on L1 spots that touch the pial surface)
    "PIA":  [0.60, 0.08, 0.03, 0.02, 0.02, 0.03, 0.06],
    # L2/3 intratelencephalic neurons (CUX2, LINC00507, ...)
    "UP":   [0.15, 0.90, 1.00, 0.50, 0.20, 0.08, 0.00],
    # layer 2 enriched
    "L2":   [0.30, 1.00, 0.55, 0.20, 0.10, 0.05, 0.00],
    # layer 3 enriched
    "L3":   [0.05, 0.50, 1.00, 0.60, 0.25, 0.10, 0.00],
    # layer 4 (granular) enriched
    "L4":   [0.05, 0.15, 0.45, 1.00, 0.45, 0.15, 0.00],
    # layer 5 enriched (PCP4, FEZF2, BCL11B, ...)
    "L5":   [0.05, 0.05, 0.20, 0.40, 1.00, 0.45, 0.05],
    # layer 6 enriched
    "L6":   [0.05, 0.03, 0.05, 0.12, 0.40, 1.00, 0.25],
    # layer 6b / subplate remnant at the grey-white border
    "L6B":  [0.02, 0.00, 0.00, 0.05, 0.15, 1.00, 0.50],
}

# extra (biological / annotation / calibration) spread of each module score around its template
BIO = {"MY": 0.20, "NEU": 0.20, "AST": 0.28, "PIA": 0.45, "UP": 0.25, "L2": 0.30, "L3": 0.30,
       "L4": 0.28, "L5": 0.22, "L6": 0.25, "L6B": 0.40}

# gene: (module, lo, hi, reliability) ; lo/hi are guessed mean ln(1+CP10k) at template 0 / 1;
# reliability scales the gene's weight inside its module (my confidence in the marker)
GENES = [
    # ---- myelin / oligodendrocytes ----
    ("MBP", "MY", 1.9, 4.9, 1.5), ("PLP1", "MY", 2.2, 5.0, 1.5), ("MOBP", "MY", 0.45, 3.3, 1.5),
    ("CNP", "MY", 0.45, 2.4, 1.0), ("MAG", "MY", 0.15, 1.4, 1.0), ("MOG", "MY", 0.15, 1.4, 1.0),
    ("CLDN11", "MY", 0.3, 2.2, 1.0), ("ERMN", "MY", 0.25, 1.8, 1.0), ("TF", "MY", 0.35, 2.6, 1.0),
    ("CRYAB", "MY", 0.9, 3.0, 0.7), ("APOD", "MY", 0.6, 2.3, 0.8), ("QDPR", "MY", 0.45, 1.5, 0.7),
    ("KLK6", "MY", 0.1, 1.0, 0.8), ("ENPP2", "MY", 0.2, 1.2, 0.8), ("SEPT4", "MY", 0.4, 1.5, 0.7),
    ("SEPTIN4", "MY", 0.4, 1.5, 0.7), ("TMEM144", "MY", 0.1, 1.0, 0.8), ("ANLN", "MY", 0.1, 1.0, 0.8),
    ("UGT8", "MY", 0.08, 0.8, 0.8), ("OPALIN", "MY", 0.08, 0.8, 0.8), ("CARNS1", "MY", 0.15, 0.9, 0.7),
    ("MAL", "MY", 0.25, 1.6, 0.8), ("PLLP", "MY", 0.1, 0.8, 0.7), ("FA2H", "MY", 0.05, 0.6, 0.7),
    ("CLDND1", "MY", 0.4, 1.2, 0.6), ("TMEM125", "MY", 0.1, 0.7, 0.6), ("HAPLN2", "MY", 0.05, 0.6, 0.6),
    ("PPP1R14A", "MY", 0.1, 1.0, 0.7), ("ST18", "MY", 0.1, 0.7, 0.6), ("GPR37", "MY", 0.15, 0.9, 0.6),
    ("SLC44A1", "MY", 0.2, 0.8, 0.5), ("NKX6-2", "MY", 0.05, 0.5, 0.5),
    # ---- pan-neuronal ----
    ("SNAP25", "NEU", 0.9, 3.8, 1.5), ("SYT1", "NEU", 0.7, 3.0, 1.2), ("NRGN", "NEU", 0.6, 3.3, 1.0),
    ("VSNL1", "NEU", 0.5, 2.8, 1.0), ("STMN2", "NEU", 0.4, 2.4, 1.0), ("GAP43", "NEU", 0.5, 2.4, 1.0),
    ("ENC1", "NEU", 0.4, 2.6, 1.0), ("CHN1", "NEU", 0.5, 2.6, 1.0), ("NEFL", "NEU", 0.4, 2.4, 1.0),
    ("CAMK2A", "NEU", 0.3, 2.0, 1.0), ("SLC17A7", "NEU", 0.2, 1.6, 1.0), ("UCHL1", "NEU", 0.5, 2.2, 1.0),
    ("THY1", "NEU", 0.5, 2.4, 1.0), ("NSF", "NEU", 0.4, 1.8, 0.8), ("RTN1", "NEU", 0.4, 1.8, 0.8),
    ("CHGB", "NEU", 0.4, 2.2, 0.8), ("OLFM1", "NEU", 0.4, 2.0, 0.8), ("NEFM", "NEU", 0.4, 2.2, 0.8),
    ("YWHAH", "NEU", 0.6, 2.2, 0.7), ("STXBP1", "NEU", 0.4, 1.6, 0.7), ("SCN2A", "NEU", 0.1, 0.9, 0.6),
    ("SV2A", "NEU", 0.2, 1.2, 0.6), ("ATP1A3", "NEU", 0.4, 1.8, 0.6), ("SNCB", "NEU", 0.5, 2.2, 0.7),
    # ---- GFAP-type astrocytes (glia limitans + white matter) ----
    ("GFAP", "AST", 0.7, 3.2, 1.5), ("CD44", "AST", 0.1, 1.3, 1.0), ("CHI3L1", "AST", 0.1, 1.5, 0.8),
    ("ID3", "AST", 0.15, 1.0, 0.8), ("AQP4", "AST", 1.0, 2.4, 1.0), ("AQP1", "AST", 0.1, 1.0, 0.7),
    ("VIM", "AST", 0.4, 1.6, 0.6), ("FABP7", "AST", 0.2, 1.0, 0.6), ("MT1M", "AST", 0.2, 1.0, 0.4),
    ("C4B", "AST", 0.1, 0.7, 0.4), ("SERPINA3", "AST", 0.1, 1.0, 0.3),
    # ---- pia / leptomeninges ----
    ("DCN", "PIA", 0.1, 2.0, 1.0), ("LUM", "PIA", 0.05, 1.4, 1.0), ("COL1A2", "PIA", 0.1, 1.6, 1.0),
    ("COL1A1", "PIA", 0.05, 1.2, 0.8), ("IGF2", "PIA", 0.1, 1.6, 0.8), ("CRABP2", "PIA", 0.05, 1.2, 0.8),
    ("SLC6A13", "PIA", 0.05, 1.0, 0.8), ("ISLR", "PIA", 0.05, 1.0, 0.7), ("MGP", "PIA", 0.6, 2.8, 0.4),
    # (PTGDS left out: it is as high in white-matter oligodendrocytes as in the meninges)
    ("OGN", "PIA", 0.02, 0.8, 0.6), ("FMOD", "PIA", 0.02, 0.8, 0.5),
    # ---- L2/3 IT neurons ----
    ("CUX2", "UP", 0.05, 0.8, 1.0), ("LINC00507", "UP", 0.05, 0.9, 1.0), ("RASGRF2", "UP", 0.1, 0.9, 0.8),
    ("CBLN2", "UP", 0.05, 0.9, 0.8), ("WFS1", "UP", 0.1, 0.7, 0.6), ("MEF2C", "UP", 0.2, 1.0, 0.5),
    # ---- layer 2 ----
    ("HPCAL1", "L2", 0.2, 1.3, 1.5), ("LAMP5", "L2", 0.15, 1.2, 1.0), ("LTK", "L2", 0.02, 0.5, 0.6),
    ("CALB1", "L2", 0.15, 1.1, 0.8), ("C1QL2", "L2", 0.05, 0.9, 0.8), ("CXCL14", "L2", 0.2, 1.2, 0.5),
    ("PCSK1", "L2", 0.1, 0.8, 0.4),
    # ---- layer 3 ----
    ("CARTPT", "L3", 0.05, 1.5, 1.2), ("FREM3", "L3", 0.03, 0.6, 0.8), ("COL5A2", "L3", 0.05, 0.7, 0.8),
    ("ADAMTS2", "L3", 0.02, 0.5, 0.6), ("PRSS12", "L3", 0.05, 0.6, 0.6), ("SERPINE2", "L3", 0.6, 1.6, 0.5),
    ("NEFH", "L3", 0.4, 1.6, 0.6), ("SYT2", "L3", 0.1, 0.8, 0.4),
    # ---- layer 4 ----
    ("RORB", "L4", 0.1, 0.9, 1.5), ("WHRN", "L4", 0.05, 0.6, 0.7), ("SCN4B", "L4", 0.2, 1.2, 0.7),
    ("IL1RAPL2", "L4", 0.03, 0.5, 0.7), ("PVALB", "L4", 0.1, 1.2, 1.0), ("KCNS1", "L4", 0.05, 0.6, 0.6),
    ("CARM1P1", "L4", 0.02, 0.5, 0.6), ("COL22A1", "L4", 0.02, 0.5, 0.6), ("FOLH1B", "L4", 0.01, 0.4, 0.4),
    ("PLCH1", "L4", 0.05, 0.5, 0.4),
    # ---- layer 5 ----
    ("PCP4", "L5", 0.5, 2.6, 2.5), ("FEZF2", "L5", 0.05, 0.7, 1.0), ("BCL11B", "L5", 0.1, 0.8, 1.0),
    ("ETV1", "L5", 0.1, 0.8, 0.8), ("TRABD2A", "L5", 0.05, 0.9, 1.0), ("HTR2C", "L5", 0.03, 0.6, 0.7),
    ("VAT1L", "L5", 0.05, 0.6, 0.8), ("SULF2", "L5", 0.1, 0.8, 0.5), ("POU3F1", "L5", 0.02, 0.4, 0.5),
    ("CRYM", "L5", 0.2, 1.3, 0.7), ("SMYD1", "L5", 0.02, 0.4, 0.4), ("DKKL1", "L5", 0.05, 0.6, 0.4),
    # ---- layer 6 ----
    ("TLE4", "L6", 0.1, 0.9, 1.0), ("FOXP2", "L6", 0.05, 0.8, 1.0), ("SYT6", "L6", 0.03, 0.7, 1.0),
    ("SEMA3E", "L6", 0.03, 0.6, 0.8), ("OPRK1", "L6", 0.02, 0.5, 0.6), ("THEMIS", "L6", 0.03, 0.6, 0.8),
    ("KRT17", "L6", 0.02, 0.8, 0.5), ("SEMA3C", "L6", 0.05, 0.6, 0.6), ("ZFPM2", "L6", 0.05, 0.6, 0.5),
    ("SULF1", "L6", 0.05, 0.6, 0.4), ("NR4A2", "L6", 0.05, 0.6, 0.6),
    # ---- layer 6b ----
    ("CTGF", "L6B", 0.02, 0.6, 1.0), ("CCN2", "L6B", 0.02, 0.6, 1.0), ("NXPH4", "L6B", 0.02, 0.6, 1.0),
    ("CPLX3", "L6B", 0.02, 0.5, 0.8),
]

# class frequencies of the hidden test set (given in TASK.md); partially used as a prior
COUNTS = np.array([1270, 1006, 3520, 994, 2675, 2455, 2323], dtype=float)
PRIOR_STRENGTH = 0.5

MISSING = []
SIGMA = {}


def _gene_sd(lo, hi):
    """Rough per-spot sd of ln(1+CP10k) for a gene whose mean is around (lo+hi)/2."""
    m = 0.5 * (lo + hi)
    v = 1.5  # typical value of a gene detected with one or two UMIs
    p = min(m / v, 0.95)
    return max(0.5, v * np.sqrt(p * (1.0 - p)))


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    n_feat = len(features)
    assert list(classes) == CLASSES, classes
    K = len(classes)

    MISSING.clear()
    modules = list(T.keys())
    # module score s_m = v_m . x + c_m
    V = {m: np.zeros(n_feat) for m in modules}
    C = {m: 0.0 for m in modules}
    prec = {m: 0.0 for m in modules}   # sum of reliability-free precisions (for noise sd)
    wsum = {m: 0.0 for m in modules}
    for g, m, lo, hi, rel in GENES:
        if g not in idx:
            MISSING.append(g)
            continue
        d = hi - lo
        nsd = _gene_sd(lo, hi) / d
        w = rel / nsd ** 2
        V[m][idx[g]] += w / d
        C[m] += -w * lo / d
        wsum[m] += w
        prec[m] += 1.0 / nsd ** 2
    sigma = {}
    for m in modules:
        V[m] /= wsum[m]
        C[m] /= wsum[m]
        noise = 1.0 / np.sqrt(prec[m])
        sigma[m] = float(np.sqrt(noise ** 2 + BIO[m] ** 2))

    W0 = np.zeros((K, n_feat))
    b = np.zeros(K)
    for m in modules:
        t = np.asarray(T[m], dtype=float)
        s2 = sigma[m] ** 2
        # logit_c += (t_c * s - t_c^2/2) / s2 with s = V x + C
        W0 += np.outer(t / s2, V[m])
        b += (t * C[m] - 0.5 * t ** 2) / s2
    b += PRIOR_STRENGTH * np.log(COUNTS / COUNTS.sum())
    b -= b.mean()

    # hidden layer: strong (one-sided) evidence for L1 and WM
    H = 3
    W1 = np.zeros((H, n_feat))
    b1 = np.zeros(H)
    W2 = np.zeros((K, H))
    # unit 0: meninges present -> L1
    W1[0] = V["PIA"]; b1[0] = C["PIA"] - 0.35
    W2[0, 0] = 6.0
    # unit 1: GFAP-type astro high while myelin is low -> L1 (glia limitans without meninges)
    W1[1] = V["AST"] - V["MY"]; b1[1] = C["AST"] - C["MY"] - 0.6
    W2[0, 1] = 4.0
    # unit 2: myelin far above grey-matter level and neurons low -> WM
    W1[2] = V["MY"] - V["NEU"]; b1[2] = C["MY"] - C["NEU"] - 0.2
    W2[6, 2] = 3.0
    W2[5, 2] = -1.0

    SIGMA.clear(); SIGMA.update(sigma)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
