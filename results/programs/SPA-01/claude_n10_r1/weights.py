"""Hand-written cortical-layer classifier for Visium DLPFC spots.

Every number below is a prior guess from neuroanatomy / published marker knowledge.
For each marker gene we write an expected abundance (counts per 10k UMIs) in each
of the 7 classes (L1, L2, L3, L4, L5, L6, WM). These are converted to the expected
value and variance of x = ln(1 + 10000*count/N) under a negative-binomial count
model for a typical spot (N ~ 3000 UMIs), and the classifier is the resulting
diagonal Gaussian discriminant (nearest centroid weighted by precision):

    logit_c = sum_g w_g * [ mu_cg * x_g - mu_cg^2 / 2 ] / var_g

w_g down-weights genes that belong to strongly co-varying modules (myelin,
neuronal, astrocytic) and genes whose layer profile I am unsure about.
"""
import numpy as np

CLASSES = ["L1", "L2", "L3", "L4", "L5", "L6", "WM"]

# (gene, module, confidence, [cp10k in L1, L2, L3, L4, L5, L6, WM])
PROFILES = [
    # ---- oligodendrocyte / myelin: rises steeply with depth, maximal in WM
    ("MBP",     "olig", 1.0, [20, 12, 20, 35, 55, 90, 250]),
    ("PLP1",    "olig", 1.0, [15, 10, 18, 30, 50, 90, 250]),
    ("MOBP",    "olig", 1.0, [2, 1, 2, 4, 8, 18, 60]),
    ("CNP",     "olig", 1.0, [3, 2, 3, 4, 6, 10, 30]),
    ("MAG",     "olig", 1.0, [1, .5, 1, 1.5, 3, 6, 18]),
    ("MOG",     "olig", 1.0, [.5, .3, .5, 1, 2, 4, 12]),
    ("CLDN11",  "olig", 1.0, [1, .5, 1, 1.5, 3, 6, 20]),
    ("TF",      "olig", 1.0, [2, 1, 2, 3, 5, 10, 35]),
    ("ERMN",    "olig", 1.0, [1, .5, 1, 1.5, 3, 6, 18]),
    ("CRYAB",   "olig", 1.0, [4, 2, 2, 3, 5, 9, 35]),
    ("APOD",    "olig", 0.8, [6, 2, 2, 3, 4, 7, 25]),
    ("QDPR",    "olig", 1.0, [2, 1, 1, 1.5, 2.5, 4, 12]),
    ("GPR37",   "olig", 1.0, [.5, .3, .5, .8, 1.5, 3, 8]),
    ("SCD",     "olig", 1.0, [3, 2, 3, 4, 6, 9, 25]),
    ("ST18",    "olig", 1.0, [.5, .3, .5, .8, 1.5, 3, 8]),
    ("MAL",     "olig", 1.0, [2, 1, 2, 3, 5, 8, 25]),
    ("CARNS1",  "olig", 1.0, [.5, .3, .5, .8, 1.2, 2, 6]),
    ("ENPP2",   "olig", 0.8, [1, .5, .8, 1, 1.5, 2.5, 8]),
    ("KLK6",    "olig", 1.0, [.3, .2, .3, .5, 1, 2, 6]),
    ("SPP1",    "olig", 0.6, [1, .5, .8, 1, 1.5, 2.5, 6]),
    # ---- astrocytes / pia / meninges / vessels: maximal in L1, second peak in WM
    ("GFAP",    "astro", 1.0, [60, 10, 5, 5, 6, 10, 40]),
    ("AQP4",    "astro", 1.0, [15, 5, 3.5, 3.5, 3.5, 4.5, 8]),
    ("SPARCL1", "astro", 0.8, [40, 25, 20, 20, 20, 20, 15]),
    ("CLU",     "astro", 0.8, [40, 20, 15, 15, 15, 16, 18]),
    ("APOE",    "astro", 0.8, [35, 12, 9, 9, 9, 10, 14]),
    ("CST3",    "astro", 0.8, [40, 18, 14, 14, 14, 16, 25]),
    ("MT3",     "astro", 0.7, [25, 14, 12, 12, 12, 13, 15]),
    ("MT2A",    "astro", 0.8, [25, 8, 6, 6, 6, 8, 14]),
    ("MT1X",    "astro", 0.8, [10, 3, 2, 2, 2, 3, 6]),
    ("MT1M",    "astro", 0.8, [6, 2, 1.5, 1.5, 1.5, 2, 4]),
    ("MT1G",    "astro", 0.8, [5, 1.5, 1, 1, 1, 1.5, 3]),
    ("VIM",     "astro", 0.4, [12, 3, 2, 2, 2, 2.5, 5]),
    ("GJA1",    "astro", 0.8, [12, 5, 4, 4, 4, 4.5, 6]),
    ("CHI3L1",  "astro", 0.7, [3, .5, .3, .3, .3, .5, 2]),
    # (vascular genes are down-weighted: large vessels cross every layer)
    ("IFITM3",  "mening", 0.3, [5, 2, 1.5, 1.5, 1.5, 2, 3]),
    ("MGP",     "mening", 0.4, [20, 3, 2, 2, 2, 2.5, 4]),
    ("PTGDS",   "mening", 0.7, [40, 8, 6, 7, 9, 14, 30]),
    ("DCN",     "mening", 0.5, [4, .5, .3, .3, .3, .3, .4]),
    ("COL1A2",  "mening", 0.5, [2, .3, .2, .2, .2, .2, .3]),
    ("IGFBP7",  "mening", 0.2, [12, 7, 6, 6, 6, 6, 7]),
    ("CXCL14",  "marker", 0.8, [6, 5, 2, 1, 1, 1, .5]),
    ("RELN",    "marker", 0.8, [2, 1, .6, .5, .5, .5, .2]),
    # ---- pan-neuronal: high in L2-L6, lower in L1, very low in WM
    ("SNAP25",  "neur", 1.0, [25, 55, 60, 60, 55, 45, 8]),
    ("SYT1",    "neur", 1.0, [8, 18, 20, 20, 18, 14, 3]),
    ("STMN2",   "neur", 1.0, [5, 12, 14, 15, 15, 12, 3]),
    ("UCHL1",   "neur", 1.0, [6, 14, 16, 16, 16, 13, 3]),
    ("THY1",    "neur", 1.0, [8, 20, 22, 22, 22, 18, 4]),
    ("GAP43",   "neur", 1.0, [5, 12, 12, 12, 11, 10, 3]),
    ("GAD1",    "neur", 0.8, [3, 5, 4.5, 4.5, 4, 3.5, .8]),
    # ---- upper-layer-biased excitatory neuron genes
    ("NRGN",    "upper", 1.0, [15, 55, 55, 48, 42, 34, 5]),
    ("CHN1",    "upper", 1.0, [8, 25, 28, 27, 24, 19, 4]),
    ("ENC1",    "upper", 1.0, [8, 30, 34, 32, 26, 18, 3]),
    ("VSNL1",   "upper", 1.0, [6, 18, 18, 17, 15, 13, 3]),
    ("CAMK2A",  "upper", 1.0, [5, 20, 20, 18, 16, 13, 3]),
    ("SCG2",    "upper", 0.8, [3, 10, 10, 9, 9, 7, 1.5]),
    ("CCK",     "marker", 0.8, [3, 15, 14, 10, 10, 14, 2]),
    ("CALB1",   "marker", 0.8, [2, 6, 4, 2, 1.5, 1.5, .3]),
    ("HPCAL1",  "marker", 1.0, [3, 10, 6, 4, 3.5, 3.5, 1]),
    ("LAMP5",   "marker", 0.8, [3, 6, 3.5, 2, 2, 3, .5]),
    ("VIP",     "marker", 0.7, [1.5, 2.5, 1.5, .8, .5, .4, .1]),
    ("CUX2",    "marker", 0.8, [.5, 3, 3, 2, 1, .6, .1]),
    ("LINC00507", "marker", 0.8, [.2, 2, 2.5, 1, .3, .2, 0]),
    ("CBLN2",   "marker", 0.8, [.2, 2, 2.5, 1, .4, .2, .05]),
    ("RASGRF2", "marker", 0.6, [.3, 2, 2, 1.2, .8, .6, .1]),
    ("C1QL2",   "marker", 0.5, [.1, 1, 1.5, .8, .5, .3, .05]),
    ("CARTPT",  "marker", 0.6, [.3, 2, 2.5, 1, 1.5, .8, .1]),
    ("FREM3",   "marker", 0.8, [.1, .5, 1.8, 1.2, .5, .3, .05]),
    # ---- mid / deep pyramidal neurons
    ("NEFL",    "deepn", 1.0, [3, 6, 12, 15, 16, 12, 3]),
    ("NEFM",    "deepn", 1.0, [2, 5, 10, 12, 12, 9, 2]),
    ("NEFH",    "deepn", 1.0, [1, 2, 5, 6, 7, 4, 2]),
    ("SST",     "marker", 0.5, [.5, 1.5, 2, 2, 2, 2.5, 1]),
    ("PVALB",   "marker", 0.8, [.2, .6, 1.5, 3, 2, 1, .2]),
    ("RORB",    "marker", 1.0, [.1, .4, 1.5, 4, 2.5, 1, .1]),
    ("WHRN",    "marker", 0.5, [.1, .2, .6, 1.5, 1, .5, .1]),
    ("PCP4",    "marker", 1.5, [2, 3, 4, 6, 20, 10, 2]),
    ("TRABD2A", "marker", 1.0, [.2, .4, 1, 1.5, 3, 1.5, .3]),
    ("FEZF2",   "marker", 0.8, [.05, .1, .3, .5, 1.5, 1.2, .2]),
    ("BCL11B",  "marker", 0.6, [.2, .5, .8, 1, 2, 1.5, .3]),
    ("HTR2C",   "marker", 0.4, [.1, .2, .4, .6, 1.5, .8, .1]),
    ("KRT17",   "marker", 0.8, [.1, .1, .2, .4, 1, 2.5, .6]),
    ("NR4A2",   "marker", 0.8, [.2, .5, .6, .8, 1.2, 2.5, .8]),
    ("SEMA3E",  "marker", 0.7, [.05, .1, .3, .4, .8, 2, .3]),
    ("SYT6",    "marker", 0.8, [.05, .1, .2, .3, 1, 2, .2]),
    ("FOXP2",   "marker", 0.8, [.1, .2, .4, .6, 1.2, 2.5, .4]),
    ("TLE4",    "marker", 0.7, [.3, .4, .5, .7, 1.2, 2.5, .6]),
    ("CTGF",    "marker", 0.6, [.2, 0, 0, 0, .1, 1, .6]),
    ("CPLX3",   "marker", 0.6, [.05, 0, 0, 0, .1, .8, .5]),
    ("NXPH4",   "marker", 0.6, [0, 0, .1, .2, .4, 1.2, .6]),
    ("THEMIS",  "marker", 0.6, [0, .05, .1, .2, .5, 1.5, .3]),
]

# assumed within-class residual correlation of genes in the same module
MODULE_RHO = {"olig": 0.35, "astro": 0.3, "mening": 0.3, "neur": 0.4,
              "upper": 0.35, "deepn": 0.4, "marker": 0.05}

N_UMI = 3000.0      # typical spot depth
NB_SIZE = 4.0       # negative-binomial size (extra spot-to-spot variability)
VAR_FLOOR = 0.05  # extra variance for uncertainty in my guessed means
# log of the class proportions stated for the test set (L1..WM)
_TEST_COUNTS = np.array([1270, 1006, 3520, 994, 2675, 2455, 2323], float)
PRIOR_WEIGHT = 1.0
# Offsets set after seeing on dev that every class is predicted about one layer
# too superficial (my guessed deep-layer contrasts are stronger than in real spots).
DEPTH_OFFSET = np.array([-0.5, -1.2, 0.0, 1.0, 1.6, 1.4, 1.8])
CLASS_BIAS = PRIOR_WEIGHT * np.log(_TEST_COUNTS / _TEST_COUNTS.sum()) + DEPTH_OFFSET


def _nb_moments(cp10k, n_umi=None):
    """Mean and variance of ln(1 + 10000*k/N) with k ~ NB(mean=cp10k*N/1e4, size)."""
    N = N_UMI if n_umi is None else n_umi
    lam = max(cp10k * N / 1e4, 1e-6)
    r = NB_SIZE
    p = r / (r + lam)
    kmax = int(lam * 6 + 40)
    k = np.arange(kmax)
    # log pmf of NB
    from math import lgamma
    lg = np.array([lgamma(r + kk) - lgamma(kk + 1) - lgamma(r) for kk in k])
    logpmf = lg + r * np.log(p) + k * np.log1p(-p)
    pmf = np.exp(logpmf)
    pmf /= pmf.sum()
    v = np.log1p(1e4 * k / N_UMI)
    m = float((pmf * v).sum())
    var = float((pmf * (v - m) ** 2).sum())
    return m, var


def profiles_moments():
    out = []
    for gene, module, conf, cp in PROFILES:
        mv = [_nb_moments(c) for c in cp]
        mu = np.array([a for a, _ in mv])
        var = np.array([b for _, b in mv])
        out.append((gene, module, conf, mu, var))
    return out


TAU_GLOBAL = 0.8   # sd (in ln units of abundance) of a shared scale error of all my guesses
TAU_MODULE = 0.35  # sd of a shared abundance shift of one module within a class


def _loading(cp):
    """d E[x] / d ln(abundance), averaged over classes."""
    e = 0.2
    up = np.array([_nb_moments(c * np.exp(e))[0] for c in cp])
    dn = np.array([_nb_moments(c * np.exp(-e))[0] for c in cp])
    return float(((up - dn) / (2 * e)).mean())


TAU_DEPTH = 0.8    # sd of ln(total UMI) across spots (QC-failing spots are kept)


def _depth_loading(cp):
    """d E[x] / d ln(N_UMI), averaged over classes."""
    e = 0.2
    up = np.array([_nb_moments(c, N_UMI * np.exp(e))[0] for c in cp])
    dn = np.array([_nb_moments(c, N_UMI * np.exp(-e))[0] for c in cp])
    return float(((up - dn) / (2 * e)).mean())


# Visium blur: a spot mixes cells of neighbouring layers (55 um spots, layer
# boundaries, lateral mRNA diffusion), and pseudobulk gradients are flatter than
# cell-type gradients. Two corrections, applied to my cell-level guesses:
#  1) compress each module's gradient towards its L3 level by exponent GAMMA
#  2) mix each class with its neighbouring classes along the depth axis.
GAMMA = {"olig": 0.75, "neur": 0.65, "upper": 0.75, "deepn": 0.8,
         "astro": 0.85, "mening": 0.85, "marker": 1.0}
MIX_SELF = 0.7


def blurred_profile(module, cp):
    cp = np.asarray(cp, float)
    ref = max(cp[2], 0.05)
    g = GAMMA[module]
    cp = ref * (np.maximum(cp, 0.01) / ref) ** g
    out = np.empty(7)
    w_nb = (1 - MIX_SELF) / 2      # weight of each neighbouring layer
    for c in range(7):
        nb = [d for d in (c - 1, c + 1) if 0 <= d < 7]
        out[c] = (1 - w_nb * len(nb)) * cp[c] + sum(w_nb * cp[d] for d in nb)
    return out


def build(features, classes):
    assert list(classes) == CLASSES
    idx = {g: i for i, g in enumerate(features)}
    F = len(features)
    W0 = np.zeros((7, F))

    rows = [(g, m, cf, blurred_profile(m, cp)) for g, m, cf, cp in PROFILES if g in idx]
    G = len(rows)
    mu = np.zeros((G, 7))
    D = np.zeros(G)
    a = np.zeros(G)
    dep = np.zeros(G)
    mods = sorted(set(p[1] for p in rows))
    M = np.zeros((G, len(mods)))
    for i, (gene, module, conf, cp) in enumerate(rows):
        mv = [_nb_moments(c) for c in cp]
        mu[i] = [m for m, _ in mv]
        D[i] = (np.mean([v for _, v in mv]) + VAR_FLOOR) / conf
        a[i] = _loading(cp)
        dep[i] = _depth_loading(cp)
        if module != "marker":
            M[i, mods.index(module)] = a[i]
    # factor-analysis covariance: independent noise + global scale + module shifts
    # + spot sequencing depth (affects sparse genes, not abundant ones)
    S = (np.diag(D) + TAU_GLOBAL ** 2 * np.outer(a, a) + TAU_MODULE ** 2 * M @ M.T
         + TAU_DEPTH ** 2 * np.outer(dep, dep))
    Si = np.linalg.inv(S)
    Wg = (Si @ mu).T                    # 7 x G
    b = -0.5 * np.einsum("gc,gc->c", mu, Si @ mu) + CLASS_BIAS
    for i, p in enumerate(rows):
        W0[:, idx[p[0]]] = Wg[:, i]
    return {"W0": W0, "b": b}
