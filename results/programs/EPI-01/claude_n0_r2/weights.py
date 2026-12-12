import numpy as np

# Hand-specified prior knowledge: for each well-known blood age CpG on the panel,
# (1st percentile beta, 99th percentile beta) as given in TASK.md, and my prior guess
# of its signed correlation with age across adulthood (literature: Hannum 2013,
# Weidner 2014, Garagnani 2012, Florath 2014, Zbiec-Piekarska 2015, Horvath 2013).
# Smoking-panel sites (AHRR, F2RL3, GPR15, GFI1, 2q37, 6p21, MYO1G, ...) and sites
# whose age direction I do not know with confidence are left out (weight 0).
AGE_SITES = {
    # ELOVL2 promoter island: the strongest blood age marker, hypermethylates with age
    "cg16867657": (0.39, 0.80, +0.90),
    "cg24724428": (0.09, 0.45, +0.87),
    "cg21572722": (0.32, 0.56, +0.83),
    # FHL2 promoter island: hypermethylates
    "cg06639320": (0.30, 0.67, +0.80),
    "cg22454769": (0.26, 0.75, +0.82),
    # KLF14 promoter island: hypermethylates
    "cg14361627": (0.10, 0.36, +0.72),
    "cg08097417": (0.12, 0.31, +0.72),
    "cg07955995": (0.02, 0.18, +0.65),
    # TRIM59 island: hypermethylates
    "cg07553761": (0.14, 0.46, +0.78),
    # OTUD7A island: hypermethylates
    "cg04875128": (0.02, 0.45, +0.68),
    # FAM123C island: hypermethylates
    "cg23606718": (0.06, 0.29, +0.68),
    # PDE4C island (Weidner 3-CpG clock): hypermethylates
    "cg17861230": (0.14, 0.45, +0.72),
    # NHLRC1 first exon island: hypermethylates
    "cg22736354": (0.20, 0.42, +0.65),
    # SLC12A5 island: hypermethylates
    "cg07547549": (0.27, 0.62, +0.60),
    # GREM1 island: hypermethylates
    "cg21296230": (0.12, 0.37, +0.55),
    # ZYG11A island: hypermethylates
    "cg06784991": (0.17, 0.37, +0.50),
    # SST shore: hypermethylates
    "cg00481951": (0.13, 0.36, +0.50),
    "cg25478614": (0.32, 0.54, +0.40),
    # HOXC4 shore: hypermethylates
    "cg18473521": (0.39, 0.77, +0.40),
    # Open-sea / shore sites that lose methylation with age
    "cg10501210": (0.33, 0.96, -0.75),   # chr1 intergenic, strong
    "cg19283806": (0.15, 0.50, -0.72),   # CCDC102B
    "cg09809672": (0.36, 0.73, -0.70),   # EDARADD
    "cg02228185": (0.57, 0.92, -0.55),   # ASPA (Weidner)
    "cg25809905": (0.49, 0.78, -0.50),   # ITGA2B (Weidner)
}

AGE_MEAN = 44.6       # training mean age
AGE_SD = 21.3         # training SD of age
AGE_SKEW_OFFSET = 0.35  # midpoint of age 1-99% range (~52 y) sits ~0.35 SD above mean
RESID_CORR_INFLATION = 3.0  # site residuals are not independent (neighbours, cell mix)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    W0 = np.zeros((1, len(features)))

    # One-factor model: z_i = r_i * age_z + sqrt(1 - r_i^2) * e_i.
    # Best linear estimate of age_z: sum a_i z_i / S with a_i = r_i / (1 - r_i^2),
    # S = sum r_i^2 / (1 - r_i^2); then shrink by 1 / (1 + k / S).
    rs = np.array([abs(v[2]) for v in AGE_SITES.values()])
    S = float(np.sum(rs ** 2 / (1 - rs ** 2)))
    shrink = 1.0 / (1.0 + RESID_CORR_INFLATION / S)

    b = AGE_MEAN
    for name, (p1, p99, r_signed) in AGE_SITES.items():
        if name not in idx:
            continue
        r = abs(r_signed)
        s = np.sign(r_signed)
        # SD from 1-99% range: normal-like (4.65) for weak sites, age-like
        # (range/SD ~ 3.5 for this age distribution) for strongly age-driven sites.
        divisor = 4.65 - (4.65 - 3.5) * r ** 2
        sd = (p99 - p1) / divisor
        mid = 0.5 * (p1 + p99)
        # mean beta: the range midpoint is shifted toward old-age direction
        mean = mid - s * AGE_SKEW_OFFSET * r ** 2 * sd
        a = r / (1 - r ** 2)
        w = AGE_SD * shrink * a / S * s / sd   # years per unit beta
        W0[0, idx[name]] = w
        b -= w * mean

    return {"W0": W0, "b": np.array([b])}
