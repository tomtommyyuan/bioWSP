"""Hand-written cortical-layer classifier for Visium DLPFC spots.

No training.  A table of marker genes (written from prior knowledge of human
neocortex) gives, for each gene, a guessed expression level (UMIs per 10,000)
in its highest layer and a relative profile across L1..L6, WM.  From that table
the expected value and variance of x = ln(1 + 1e4 * count / total) are computed
analytically (Poisson counting noise + log-normal spot-to-spot variation), and
the class logits are a diagonal shared-variance Gaussian discriminant (LDA) on
those genes, which is linear in x.  Correlated genes of the same program are
down-weighted, and a quarter of the log class prior is added.
"""
import math
import numpy as np

CLASSES = ["L1", "L2", "L3", "L4", "L5", "L6", "WM"]

# group -> {gene: (level per 10k in the reference class, profile over L1..WM)}
#                     L1    L2    L3    L4    L5    L6    WM
MYELIN = [.06, .04, .07, .12, .20, .35, 1.0]
MYELIN_STEEP = [.03, .02, .04, .08, .15, .30, 1.0]

GENES = {
    # oligodendrocyte / myelin program: rises steeply with depth, maximal in WM
    "myelin": {
        "MBP": (250, MYELIN),
        "PLP1": (200, MYELIN),
        "MOBP": (40, MYELIN_STEEP),
        "CNP": (25, MYELIN),
        "MAG": (10, MYELIN_STEEP),
        "MOG": (8, MYELIN_STEEP),
        "CLDN11": (20, MYELIN_STEEP),
        "TF": (30, MYELIN_STEEP),
        "ERMN": (10, MYELIN_STEEP),
        "QDPR": (10, MYELIN),
        "SEPT4": (15, MYELIN),
        "TMEM144": (6, MYELIN_STEEP),
        "ENPP2": (10, MYELIN_STEEP),
        "KLK6": (6, MYELIN_STEEP),
        "GPR37": (6, MYELIN_STEEP),
        "PPP1R14A": (8, MYELIN_STEEP),
        "CNDP1": (5, MYELIN_STEEP),
        "OPALIN": (5, MYELIN_STEEP),
        "MAL": (15, MYELIN),
        "UGT8": (4, MYELIN_STEEP),
        "FA2H": (3, MYELIN_STEEP),
        "TPPP": (10, MYELIN),
        "CRYAB": (40, [.25, .08, .10, .12, .20, .35, 1.0]),
        "APOD": (30, [.50, .10, .12, .15, .20, .35, 1.0]),
        "SPP1": (15, [.20, .05, .07, .10, .15, .30, 1.0]),
        "PTGDS": (50, [.70, .20, .20, .25, .30, .45, 1.0]),
    },
    # astrocytes (glia limitans of L1, fibrous astrocytes of WM)
    "astro": {
        "GFAP": (60, [1.0, .20, .10, .10, .12, .18, .70]),
        "AQP4": (15, [1.0, .40, .30, .30, .30, .35, .50]),
        "GJA1": (8, [1.0, .50, .45, .45, .45, .50, .60]),
        "CD44": (3, [1.0, .20, .20, .20, .20, .30, .80]),
        "MT2A": (30, [1.0, .50, .50, .50, .50, .60, .80]),
        "VIM": (10, [1.0, .30, .30, .30, .30, .35, .60]),
        "APOE": (40, [1.0, .60, .60, .60, .60, .60, .80]),
    },
    # pia / leptomeninges / pial vessels next to L1
    "meninges": {
        "MGP": (8, [1.0, .25, .20, .20, .20, .20, .30]),
        "DCN": (5, [1.0, .10, .08, .08, .08, .08, .10]),
        "COL1A2": (3, [1.0, .10, .08, .08, .08, .08, .10]),
    },
    # pan-neuronal: high in L2-L6, lower in L1 (neuropil), very low in WM
    "neuron": {
        "SNAP25": (80, [.35, .90, 1.0, 1.0, .95, .85, .12]),
        "SYT1": (30, [.35, .90, 1.0, 1.0, .95, .85, .12]),
        "STMN2": (20, [.30, .80, 1.0, 1.0, 1.0, .90, .12]),
        "UCHL1": (15, [.30, .90, 1.0, 1.0, 1.0, .90, .15]),
        "THY1": (20, [.30, .80, 1.0, 1.0, 1.0, .85, .15]),
        "NEFL": (20, [.20, .50, .90, .90, 1.0, .70, .20]),
        "NEFM": (15, [.15, .45, .90, .85, 1.0, .60, .12]),
        "NEFH": (6, [.10, .25, .80, .80, 1.0, .50, .10]),
    },
    # upper-layer excitatory neuron genes
    "upper": {
        "NRGN": (60, [.40, 1.0, 1.0, .70, .60, .45, .08]),
        "CAMK2A": (25, [.35, 1.0, 1.0, .80, .75, .65, .10]),
        "ENC1": (20, [.30, 1.0, 1.0, .80, .70, .55, .08]),
        "VSNL1": (20, [.35, 1.0, 1.0, .80, .65, .50, .08]),
        "CCK": (15, [.40, 1.0, 1.0, .60, .50, .70, .06]),
    },
    "L1": {
        "RELN": (3, [1.0, .50, .30, .30, .30, .30, .05]),
        "NDNF": (1.5, [1.0, .40, .15, .10, .10, .10, .05]),
        "CXCL14": (6, [.80, 1.0, .50, .30, .20, .20, .05]),
        "LAMP5": (5, [.80, 1.0, .60, .30, .20, .20, .05]),
    },
    "L2": {
        "HPCAL1": (8, [.40, 1.0, .60, .40, .40, .35, .15]),
        "CUX2": (4, [.20, 1.0, .90, .70, .25, .15, .05]),
        "CALB1": (8, [.40, 1.0, .75, .35, .25, .20, .05]),
        "C1QL2": (2, [.20, 1.0, .50, .20, .10, .10, .02]),
        "LINC00507": (3, [.20, 1.0, .90, .40, .15, .10, .02]),
        "WFS1": (3, [.20, 1.0, .70, .40, .30, .30, .05]),
    },
    "L3": {
        "FREM3": (2, [.10, .50, 1.0, .50, .20, .10, .02]),
        "CARTPT": (4, [.20, .80, 1.0, .40, .20, .20, .02]),
        "COL5A2": (2, [.10, .60, 1.0, .60, .30, .20, .10]),
        "ADCYAP1": (3, [.20, .80, 1.0, .60, .50, .30, .05]),
        "PVALB": (3, [.10, .40, .90, 1.0, .70, .40, .05]),
        "SYT2": (2, [.10, .30, .80, 1.0, .80, .40, .05]),
    },
    "L4": {
        "RORB": (4, [.10, .25, .55, 1.0, .60, .25, .05]),
        "WHRN": (1, [.10, .20, .40, 1.0, .50, .20, .05]),
        "PLCH1": (2, [.10, .30, .60, 1.0, .70, .30, .05]),
    },
    "L5": {
        "PCP4": (30, [.15, .20, .35, .60, 1.0, .60, .15]),
        "TRABD2A": (4, [.10, .20, .40, .60, 1.0, .50, .05]),
        "BCL11B": (3, [.15, .30, .30, .40, 1.0, .60, .05]),
        "FEZF2": (1.5, [.05, .10, .15, .30, 1.0, .60, .05]),
        "VAT1L": (2, [.05, .10, .30, .40, 1.0, .40, .05]),
        "ETV1": (3, [.10, .20, .30, .50, 1.0, .70, .05]),
        "CRYM": (6, [.10, .30, .50, .60, 1.0, .90, .10]),
        "POU3F1": (.8, [.10, .10, .20, .30, 1.0, .30, .05]),
        "HTR2C": (2, [.10, .10, .20, .40, 1.0, .60, .05]),
    },
    "L6": {
        "KRT17": (2, [.05, .05, .05, .10, .30, 1.0, .30]),
        "SYT6": (2, [.05, .05, .10, .20, .50, 1.0, .15]),
        "TLE4": (4, [.10, .20, .20, .30, .60, 1.0, .20]),
        "FOXP2": (4, [.05, .10, .15, .20, .50, 1.0, .15]),
        "NTNG2": (3, [.05, .10, .20, .30, .60, 1.0, .20]),
        "THEMIS": (2, [.05, .10, .15, .20, .40, 1.0, .20]),
        "NR4A2": (3, [.10, .15, .20, .20, .40, 1.0, .40]),
        "CTGF": (2, [.05, .05, .05, .05, .15, 1.0, .40]),
        "NXPH4": (1.5, [.05, .05, .05, .10, .30, 1.0, .40]),
        "CPLX3": (1, [.05, .05, .05, .10, .20, 1.0, .30]),
        "SEMA3E": (2, [.05, .10, .10, .20, .50, 1.0, .15]),
        "OPRK1": (1, [.05, .10, .10, .20, .40, 1.0, .20]),
    },
}

# test-set class sizes given in TASK.md (used as a mild prior)
CLASS_COUNTS = [1270, 1006, 3520, 994, 2675, 2455, 2323]

TOTALS = (1500.0, 3000.0, 6000.0)  # plausible spot UMI totals
SIGMA_BIO = 0.6                    # log-normal spot-to-spot variation
RHO = 0.2                          # assumed within-program correlation
PRIOR_WEIGHT = 0.25
VAR_FLOOR = 0.02


def _moments(lam):
    """Mean and variance of x = ln(1+1e4*c/T) for c ~ Poisson(lam' * T / 1e4),
    lam' = lam * lognormal(SIGMA_BIO), T uniform over TOTALS."""
    z, wz = np.polynomial.hermite_e.hermegauss(15)
    wz = wz / wz.sum()
    e1 = 0.0
    e2 = 0.0
    for T in TOTALS:
        for zi, wi in zip(z, wz):
            l = lam * math.exp(SIGMA_BIO * zi - SIGMA_BIO ** 2 / 2)
            mu = l * T / 1e4
            cmax = int(mu + 12 * math.sqrt(mu) + 20)
            c = np.arange(cmax + 1, dtype=float)
            logfact = np.concatenate([[0.0], np.cumsum(np.log(c[1:]))])
            pmf = np.exp(c * math.log(mu) - mu - logfact)
            xv = np.log1p(1e4 * c / T)
            e1 += wi * np.sum(pmf * xv) / len(TOTALS)
            e2 += wi * np.sum(pmf * xv ** 2) / len(TOTALS)
    return e1, e2 - e1 ** 2


def gene_table():
    rows = []
    for group, genes in GENES.items():
        n = len(genes)
        f = 1.0 / (1.0 + RHO * (n - 1))
        for g, (level, prof) in genes.items():
            rows.append((g, group, f, [level * p for p in prof]))
    return rows


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    K = len(classes)
    assert list(classes) == CLASSES
    W0 = np.zeros((K, len(features)))
    b = np.zeros(K)
    for g, group, f, lams in gene_table():
        if g not in idx:
            continue
        mom = [_moments(l) for l in lams]
        m = np.array([a for a, _ in mom])
        v = np.mean([s for _, s in mom]) + VAR_FLOOR
        W0[:, idx[g]] += f * m / v
        b += -f * m ** 2 / (2 * v)
    prior = np.array(CLASS_COUNTS, float)
    prior /= prior.sum()
    b += PRIOR_WEIGHT * np.log(prior)
    return {"W0": W0, "b": b}
