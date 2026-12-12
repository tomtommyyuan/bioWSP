import numpy as np

# Hand-written model: naive-Bayes / LDA-style nearest-centroid classifier on ~75 marker genes.
#
# For each marker gene I write down, from prior knowledge of the human neocortex (Maynard et al.
# 2021 spatialLIBD layer markers, human snRNA-seq cortical cell-type markers, classic laminar
# markers), the expected number of UMIs of that gene in a Visium spot of each class
# (L1, L2, L3, L4, L5, L6, WM), assuming a spot of ~3000 UMIs.
# build() turns these counts into the expected mean and variance of x = ln(1 + 1e4*count/total)
# under a negative-binomial count model, and uses a shared (pooled over classes) variance per gene
# so that the log-likelihood comparison between classes is linear in x:
#     logit_c = sum_g r_g * [ mu_gc * x_g - mu_gc^2 / 2 ] / var_g + log-prior_c
# r_g is a hand-set reliability weight (how much I trust the marker / how independent it is).

LAMBDA = {
    # gene:      (r,   [L1,   L2,   L3,   L4,   L5,   L6,   WM])
    # --- pan-neuronal: high in grey matter, lower in L1, low in WM
    "SNAP25":  (1.0, [4.0, 12.0, 14.0, 14.0, 13.0, 10.0, 2.5]),
    "NRGN":    (0.8, [4.0, 14.0, 14.0, 11.0, 8.0, 6.0, 1.5]),
    "SYT1":    (0.5, [2.0, 6.0, 7.0, 7.0, 7.0, 6.0, 1.2]),
    "STMN2":   (0.5, [1.0, 3.0, 4.0, 4.5, 5.0, 4.0, 0.8]),
    "VSNL1":   (0.5, [1.5, 6.0, 6.0, 5.0, 4.0, 3.0, 0.7]),
    "ENC1":    (0.5, [1.5, 6.0, 6.0, 4.5, 3.5, 2.8, 0.5]),
    "CAMK2A":  (0.5, [1.5, 5.0, 5.5, 4.5, 3.5, 3.0, 0.6]),
    "NEFL":    (0.7, [0.8, 2.5, 5.0, 5.5, 6.0, 4.0, 0.8]),
    "NEFM":    (0.6, [0.6, 2.0, 4.0, 4.5, 5.0, 3.5, 0.6]),
    "NEFH":    (0.7, [0.3, 0.6, 1.8, 2.2, 2.5, 1.3, 0.4]),
    # --- oligodendrocytes / myelin: increase with depth, maximal in WM
    "MBP":     (1.2, [5.0, 3.0, 3.5, 5.0, 7.0, 14.0, 45.0]),
    "PLP1":    (1.0, [5.0, 3.0, 3.5, 5.0, 8.0, 16.0, 50.0]),
    "MOBP":    (1.0, [0.5, 0.3, 0.4, 0.6, 1.0, 2.5, 9.0]),
    "MOG":     (0.5, [0.2, 0.1, 0.15, 0.25, 0.4, 0.9, 3.0]),
    "MAG":     (0.4, [0.15, 0.1, 0.1, 0.2, 0.3, 0.7, 2.5]),
    "CLDN11":  (0.5, [0.6, 0.4, 0.5, 0.7, 1.0, 2.2, 7.0]),
    "CNP":     (0.4, [1.0, 0.8, 0.9, 1.1, 1.5, 2.5, 6.0]),
    "TF":      (0.5, [0.7, 0.4, 0.5, 0.8, 1.2, 2.5, 8.0]),
    "ERMN":    (0.4, [0.3, 0.2, 0.2, 0.3, 0.5, 1.0, 3.5]),
    "CRYAB":   (0.6, [2.0, 1.0, 1.1, 1.4, 2.0, 3.5, 12.0]),
    "SCD":     (0.4, [1.0, 0.8, 0.9, 1.1, 1.5, 2.5, 6.0]),
    "APOD":    (0.4, [1.5, 0.6, 0.6, 0.8, 1.1, 2.0, 6.0]),
    "ENPP2":   (0.3, [0.2, 0.1, 0.1, 0.2, 0.3, 0.7, 2.5]),
    "TMEM144": (0.3, [0.1, 0.05, 0.05, 0.1, 0.2, 0.4, 1.5]),
    "ST18":    (0.3, [0.1, 0.05, 0.05, 0.1, 0.2, 0.4, 1.5]),
    "CARNS1":  (0.3, [0.1, 0.05, 0.05, 0.1, 0.2, 0.4, 1.5]),
    "OPALIN":  (0.3, [0.05, 0.03, 0.03, 0.05, 0.1, 0.2, 0.8]),
    "SPP1":    (0.3, [0.3, 0.1, 0.1, 0.2, 0.3, 0.6, 2.0]),
    # --- astrocytes (glia limitans), meninges, vasculature: L1 (fibrous astrocytes also in WM)
    "GFAP":    (1.0, [12.0, 2.0, 1.0, 1.0, 1.0, 1.5, 9.0]),
    "AQP4":    (0.8, [4.0, 1.2, 0.8, 0.8, 0.8, 1.0, 1.5]),
    "MT1G":    (0.5, [2.0, 0.6, 0.4, 0.4, 0.4, 0.5, 0.8]),
    "MT2A":    (0.4, [8.0, 3.0, 2.5, 2.5, 2.5, 3.0, 5.0]),
    "FABP7":   (0.3, [0.8, 0.3, 0.2, 0.2, 0.2, 0.2, 0.3]),
    "CLU":     (0.3, [12.0, 6.0, 5.0, 5.0, 5.0, 5.0, 6.0]),
    "APOE":    (0.3, [8.0, 3.0, 2.5, 2.5, 2.5, 3.0, 4.0]),
    "VIM":     (0.5, [2.5, 0.6, 0.4, 0.4, 0.4, 0.5, 1.0]),
    "MGP":     (0.5, [3.0, 0.4, 0.3, 0.3, 0.3, 0.3, 0.5]),
    "PTGDS":   (0.3, [8.0, 1.0, 1.0, 1.0, 1.5, 3.0, 8.0]),
    "IFITM3":  (0.3, [1.5, 0.4, 0.3, 0.3, 0.3, 0.4, 0.6]),
    "DCN":     (0.3, [1.5, 0.15, 0.1, 0.1, 0.1, 0.15, 0.3]),
    "COL1A2":  (0.3, [1.0, 0.1, 0.08, 0.08, 0.08, 0.1, 0.2]),
    "RELN":    (0.4, [0.5, 0.3, 0.15, 0.1, 0.1, 0.1, 0.03]),
    "NDNF":    (0.3, [0.25, 0.08, 0.03, 0.03, 0.03, 0.03, 0.01]),
    "CXCL14":  (0.4, [0.8, 0.8, 0.4, 0.2, 0.2, 0.15, 0.1]),
    # --- upper layers (L2 / L3)
    "HPCAL1":  (1.0, [0.8, 2.5, 1.6, 1.0, 0.8, 0.6, 0.3]),
    "LAMP5":   (0.6, [0.4, 1.2, 0.8, 0.3, 0.25, 0.3, 0.05]),
    "CUX2":    (0.6, [0.05, 0.4, 0.45, 0.3, 0.1, 0.06, 0.02]),
    "CALB1":   (0.6, [0.2, 1.0, 0.8, 0.3, 0.2, 0.15, 0.03]),
    "C1QL2":   (0.5, [0.03, 0.4, 0.25, 0.06, 0.03, 0.03, 0.01]),
    "CARTPT":  (0.5, [0.1, 0.6, 1.0, 0.3, 0.15, 0.1, 0.03]),
    "FREM3":   (0.5, [0.02, 0.2, 0.35, 0.15, 0.05, 0.03, 0.01]),
    "RASGRF2": (0.5, [0.05, 0.4, 0.4, 0.25, 0.1, 0.08, 0.02]),
    "CAMK2N1": (0.6, [3.0, 12.0, 12.0, 9.0, 6.0, 4.5, 1.0]),
    "ADCYAP1": (0.3, [0.05, 0.5, 0.6, 0.25, 0.15, 0.08, 0.02]),
    # --- L4
    "RORB":    (0.7, [0.02, 0.06, 0.2, 0.45, 0.3, 0.1, 0.02]),
    "PVALB":   (0.5, [0.03, 0.1, 0.4, 0.7, 0.4, 0.1, 0.02]),
    "SYT2":    (0.4, [0.03, 0.1, 0.3, 0.5, 0.4, 0.15, 0.02]),
    # --- L5
    "PCP4":    (1.5, [0.4, 0.8, 1.5, 2.0, 5.0, 2.5, 0.4]),
    "TRABD2A": (0.7, [0.03, 0.08, 0.15, 0.25, 0.7, 0.3, 0.03]),
    "HTR2C":   (0.6, [0.02, 0.04, 0.1, 0.2, 0.5, 0.3, 0.03]),
    "FEZF2":   (0.5, [0.01, 0.02, 0.03, 0.06, 0.25, 0.15, 0.02]),
    "BCL11B":  (0.5, [0.03, 0.06, 0.08, 0.12, 0.35, 0.25, 0.03]),
    "VAT1L":   (0.5, [0.03, 0.06, 0.2, 0.2, 0.45, 0.2, 0.03]),
    "ETV1":    (0.4, [0.03, 0.06, 0.1, 0.15, 0.4, 0.25, 0.03]),
    "CRYM":    (0.4, [0.1, 0.3, 0.4, 0.5, 0.9, 0.8, 0.1]),
    # --- L6 (L6 IT, L6 CT, L6b)
    "KRT17":   (0.6, [0.02, 0.02, 0.03, 0.04, 0.12, 0.5, 0.15]),
    "TLE4":    (0.5, [0.03, 0.04, 0.06, 0.08, 0.2, 0.5, 0.08]),
    "FOXP2":   (0.5, [0.03, 0.04, 0.05, 0.08, 0.2, 0.5, 0.08]),
    "SEMA3E":  (0.5, [0.01, 0.02, 0.03, 0.04, 0.12, 0.4, 0.06]),
    "SYT6":    (0.5, [0.01, 0.02, 0.03, 0.04, 0.12, 0.35, 0.06]),
    "NTNG2":   (0.4, [0.04, 0.06, 0.1, 0.12, 0.25, 0.5, 0.1]),
    "NR4A2":   (0.4, [0.04, 0.05, 0.06, 0.08, 0.15, 0.4, 0.15]),
    "CTGF":    (0.3, [0.02, 0.02, 0.02, 0.02, 0.04, 0.25, 0.1]),
    "NXPH4":   (0.4, [0.01, 0.01, 0.02, 0.03, 0.08, 0.3, 0.12]),
    "THEMIS":  (0.4, [0.01, 0.02, 0.03, 0.04, 0.12, 0.3, 0.05]),
    "OPRK1":   (0.3, [0.01, 0.01, 0.02, 0.03, 0.06, 0.2, 0.06]),
}

SPOT_TOTAL = 3000.0     # assumed typical UMIs per spot
# Global correction of the counts above: a large share of a Visium spot's UMIs goes to MALAT1,
# mitochondrial and ribosomal transcripts, so marker genes get a smaller share than in a
# "clean" cell profile.
LAMBDA_SCALE = 0.35
NB_SIZE = 1.5           # negative-binomial size (overdispersion from varying cell mixtures)
VAR_FLOOR = 0.05
# weak log-prior (roughly the class frequencies of a whole section); goal is macro-F1
PRIOR = np.array([1270, 1006, 3520, 994, 2675, 2455, 2323], dtype=float)
PRIOR_STRENGTH = 0.3
# per-class bias adjustments (hand-set)
#                      L1    L2    L3   L4   L5   L6   WM
CLASS_SHIFT = np.array([0.0, -0.6, 0.3, 0.5, 1.0, 0.0, 4.5])


def _nb_moments(lam, size=NB_SIZE, total=SPOT_TOTAL, kmax=600):
    """Mean and variance of ln(1 + 1e4*k/total) for k ~ NegBin(mean=lam, size)."""
    k = np.arange(kmax + 1, dtype=float)
    p = size / (size + lam)
    # log pmf of NB: lgamma(k+size)-lgamma(size)-lgamma(k+1) + size*log(p) + k*log(1-p)
    from math import lgamma
    lg = np.array([lgamma(kk + size) - lgamma(size) - lgamma(kk + 1) for kk in k])
    logpmf = lg + size * np.log(p) + k * np.log1p(-p)
    pmf = np.exp(logpmf)
    pmf /= pmf.sum()
    v = np.log1p(1e4 * k / total)
    m = float((pmf * v).sum())
    var = float((pmf * v * v).sum() - m * m)
    return m, var


# Depth adaptation. A spot's sequencing depth changes the expected x of low-expressed genes
# (dropouts), not just of one class. For a template whose mean scales by a factor gamma, the
# Gaussian log-likelihood (divided by gamma) is  mu.x - 0.5*gamma*|mu|^2, which stays linear in
# x if gamma is a linear function of x. Depth is read from D = sum of x over all genes: under a
# Zipf-like background transcriptome matching 730-2460 detected genes per spot, D is ~2450 at
# a typical spot and grows ~ depth^0.36. Each marker's own depth elasticity (from the NB model)
# is divided by 0.36 to get its sensitivity to D.
DEPTH_ADAPT = False   # tried on dev: no gain (0.575 vs 0.578), so disabled
D0 = 2450.0
D_ELASTICITY = 0.36


def _depth_elasticity(lam):
    """d ln E[x] / d ln(depth) for a gene of mean count lam at the reference depth."""
    lo, hi = 1500.0, 6000.0
    m_lo, _ = _nb_moments(lam * lo / SPOT_TOTAL, total=lo)
    m_hi, _ = _nb_moments(lam * hi / SPOT_TOTAL, total=hi)
    return np.log(max(m_hi, 1e-9) / max(m_lo, 1e-9)) / np.log(hi / lo)


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    C, G = len(classes), len(features)
    W0 = np.zeros((C, G))
    b = np.zeros(C)
    depth_coef = np.zeros(C)   # per-class coefficient on beta = D / D0
    for g, (r, lams) in LAMBDA.items():
        if g not in idx:
            continue
        lams = LAMBDA_SCALE * np.asarray(lams, dtype=float)
        mom = [_nb_moments(l) for l in lams]
        mu = np.array([m for m, _ in mom])
        var = max(float(np.mean([v for _, v in mom])), VAR_FLOOR)
        w = r / var
        W0[:, idx[g]] += w * mu
        pen = 0.5 * w * mu ** 2
        if DEPTH_ADAPT:
            # gamma_g = 1 + e_g * (beta - 1), e_g = elasticity relative to D
            e = np.array([_depth_elasticity(l) for l in lams]) / D_ELASTICITY
            e = np.clip(e, 0.0, 2.0)
            b += -pen * (1.0 - e)
            depth_coef += -pen * e
        else:
            b += -pen
    if DEPTH_ADAPT:
        W0 += depth_coef[:, None] / D0
    p = PRIOR / PRIOR.sum()
    b += PRIOR_STRENGTH * np.log(p) + CLASS_SHIFT
    b -= b.mean()
    return {"W0": W0, "b": b}
