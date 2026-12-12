import numpy as np

# Hand-set linear epigenetic clock for blood (450K array).
#
# Each well-known age-associated CpG gives its own age estimate by inverting a
# linear "beta = mean + slope * (age - mean_age)" relation. The slope is derived
# from the site's training 1st-99th percentile range (the task table), an assumed
# correlation with age r (from the literature: Hannum 2013, Weidner 2014,
# Garagnani 2012, Florath 2014, Zbiec-Piekarska 2015), and its sign.
# Estimates are combined with inverse-error-variance weights (down-weighting
# neighbouring sites of the same gene, whose errors are correlated), then shrunk
# slightly toward the mean age.

AGE_MEAN = 44.6
AGE_SD = 21.3
# the training ages are roughly uniform over 15..94, so the 1st-99th percentile
# span of a strongly age-driven site is ~3.4 SD; with noise, nearer normal (4.65)
SPAN_IN_SD = 3.8

# name: (p1, p99, sign, r, cluster)
SITES = {
    "cg16867657": (0.39, 0.80, +1, 0.90, "ELOVL2"),
    "cg24724428": (0.09, 0.45, +1, 0.85, "ELOVL2"),
    "cg21572722": (0.32, 0.56, +1, 0.80, "ELOVL2"),
    "cg22454769": (0.26, 0.75, +1, 0.85, "FHL2"),
    "cg06639320": (0.30, 0.67, +1, 0.80, "FHL2"),
    "cg14361627": (0.10, 0.36, +1, 0.75, "KLF14"),
    "cg08097417": (0.12, 0.31, +1, 0.75, "KLF14"),
    "cg07955995": (0.02, 0.18, +1, 0.70, "KLF14"),
    "cg09809672": (0.36, 0.73, -1, 0.75, "EDARADD"),
    "cg10501210": (0.33, 0.96, -1, 0.70, "chr1"),
    "cg02228185": (0.57, 0.92, -1, 0.65, "ASPA"),
    "cg25809905": (0.49, 0.78, -1, 0.60, "ITGA2B"),
    "cg19283806": (0.15, 0.50, -1, 0.70, "CCDC102B"),
    "cg04875128": (0.02, 0.45, +1, 0.70, "OTUD7A"),
    "cg17861230": (0.14, 0.45, +1, 0.75, "PDE4C"),
    "cg07553761": (0.14, 0.46, +1, 0.75, "TRIM59"),
    "cg23606718": (0.06, 0.29, +1, 0.80, "FAM123C"),
    "cg07547549": (0.27, 0.62, +1, 0.65, "SLC12A5"),
    "cg21296230": (0.12, 0.37, +1, 0.60, "GREM1"),
    "cg22736354": (0.20, 0.42, +1, 0.70, "NHLRC1"),
    "cg00481951": (0.13, 0.36, +1, 0.60, "SST"),
    "cg25478614": (0.32, 0.54, +1, 0.55, "SST"),
    "cg06784991": (0.17, 0.37, +1, 0.55, "ZYG11A"),
    "cg04208403": (0.48, 0.67, -1, 0.50, "ZNF423"),
    "cg02650266": (0.03, 0.23, +1, 0.50, "chr4"),
    "cg18473521": (0.39, 0.77, +1, 0.50, "HOXC4"),
}

SHRINK = 0.8277
OFFSET = 6.23
# extra weight on age-decreasing sites, so that a uniform array-batch shift of
# all beta values partly cancels between rising and falling sites
NEG_BOOST = 3.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    clusters = {}
    for v in SITES.values():
        clusters[v[4]] = clusters.get(v[4], 0) + 1

    coefs = np.zeros(n)  # age_i = AGE_MEAN + coef_i * (x_i - m_i)
    centers = np.zeros(n)
    w = np.zeros(n)
    for name, (p1, p99, sign, r, cl) in SITES.items():
        i = idx[name]
        m = 0.5 * (p1 + p99)
        sd_x = (p99 - p1) / SPAN_IN_SD
        beta = sign * r * sd_x / AGE_SD  # beta units per year
        coefs[i] = 1.0 / beta
        centers[i] = m
        err_var = AGE_SD ** 2 * (1 - r ** 2) / r ** 2
        w[i] = (1.0 / err_var) / np.sqrt(clusters[cl])
        if sign < 0:
            w[i] *= NEG_BOOST
    w = w / w.sum()

    W0 = SHRINK * w * coefs
    b = AGE_MEAN + OFFSET - np.dot(W0, centers)
    return {
        "W0": W0.reshape(1, n).astype(np.float64),
        "b": np.array([b], dtype=np.float64),
    }
