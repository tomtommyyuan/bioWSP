import numpy as np

# Hand-set linear epigenetic age model.
#
# For each age-associated CpG we take, from prior knowledge, the sign and an assumed
# correlation r with age in whole blood. From the training 1st-99th percentile range of
# the site (given in TASK.md) we derive its slope (beta units per year) and the beta value
# at the centre of the age distribution. Each site then gives its own "calibration" age
# estimate, age_i = a_i + (beta - mid_i) / slope_i; these are averaged with precision
# weights r^2/(1-r^2) (down-weighted for adjacent CpGs of the same locus, whose noise is
# shared), and the result is shrunk slightly toward the mean age. Everything collapses to
# one linear layer W0 @ x + b.

AGE_MEAN = 44.6
AGE_SD = 21.3
SHRINK = 0.93          # var_age / (var_age + var_err) with an assumed ~5.5-6 y combined error

# feature: (lo, hi, signed r, locus group)
SITES = {
    # ELOVL2 - the strongest blood age marker, gains methylation with age
    "cg16867657": (0.39, 0.80, +0.90, "ELOVL2"),
    "cg24724428": (0.09, 0.45, +0.85, "ELOVL2"),
    "cg21572722": (0.32, 0.56, +0.80, "ELOVL2"),
    # FHL2 promoter island, gains
    "cg06639320": (0.30, 0.67, +0.80, "FHL2"),
    "cg22454769": (0.26, 0.75, +0.82, "FHL2"),
    # KLF14 promoter island, gains
    "cg14361627": (0.10, 0.36, +0.72, "KLF14"),
    "cg08097417": (0.12, 0.31, +0.70, "KLF14"),
    "cg07955995": (0.02, 0.18, +0.65, "KLF14"),
    # other well-replicated gains (Hannum / Weidner / Florath / forensic panels)
    "cg07553761": (0.14, 0.46, +0.75, "TRIM59"),
    "cg04875128": (0.02, 0.45, +0.72, "OTUD7A"),
    "cg23606718": (0.06, 0.29, +0.75, "FAM123C"),
    "cg22736354": (0.20, 0.42, +0.65, "NHLRC1"),
    "cg17861230": (0.14, 0.45, +0.70, "PDE4C"),
    "cg06784991": (0.17, 0.37, +0.60, "ZYG11A"),
    "cg21296230": (0.12, 0.37, +0.55, "GREM1"),
    "cg00481951": (0.13, 0.36, +0.55, "SST"),
    "cg25478614": (0.32, 0.54, +0.45, "SST"),
    "cg07547549": (0.27, 0.62, +0.60, "SLC12A5"),
    "cg02650266": (0.03, 0.23, +0.50, "chr4"),
    "cg18473521": (0.39, 0.77, +0.35, "HOXC4"),
    "cg21322436": (0.18, 0.38, +0.30, "CNTNAP2"),
    # well-replicated losses
    "cg09809672": (0.36, 0.73, -0.72, "EDARADD"),
    "cg02228185": (0.57, 0.92, -0.65, "ASPA"),
    "cg25809905": (0.49, 0.78, -0.55, "ITGA2B"),
    "cg19283806": (0.15, 0.50, -0.70, "CCDC102B"),
    "cg10501210": (0.33, 0.96, -0.70, "chr1_207"),
    "cg04208403": (0.48, 0.67, -0.45, "ZNF423"),
    "cg01528542": (0.50, 0.84, -0.35, "chr12"),
    "cg25949550": (0.12, 0.24, -0.30, "CNTNAP2"),
}
# Smoking sites (AHRR, 2q37, GFI1, 6p21, F2RL3, GPR15, MYO1G, CPOX, PRSS23, ...) and sites
# whose age direction I do not know with confidence get weight 0.

UNIFORM_SPAN_SD = 3.39   # 1-99% range of a flat-ish age distribution, in age SDs
NORMAL_SPAN_SD = 4.65    # 1-99% range of a normal, in SDs
MID_AGE_SHIFT = 7.5      # midpoint of 1st/99th age percentiles (~52) minus mean age


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    groups = {}
    for f, (_, _, _, g) in SITES.items():
        groups[g] = groups.get(g, 0) + 1

    coefs = {}
    intercepts = {}
    weights = {}
    for f, (lo, hi, r, g) in SITES.items():
        a = abs(r)
        span = hi - lo
        # range of beta = slope * age_sd * sqrt(uniform part^2 + noise part^2)
        denom = AGE_SD * np.sqrt(UNIFORM_SPAN_SD ** 2 + NORMAL_SPAN_SD ** 2 * (1 - a * a) / (a * a))
        slope = np.sign(r) * span / denom
        mid = 0.5 * (lo + hi)
        a_mid = AGE_MEAN + MID_AGE_SHIFT * a * a
        # age_i = a_mid + (beta - mid) / slope
        coefs[f] = 1.0 / slope
        intercepts[f] = a_mid - mid / slope
        weights[f] = (a * a / (1 - a * a)) / np.sqrt(groups[g])

    wsum = sum(weights.values())
    W0 = np.zeros((1, len(features)))
    est_intercept = 0.0
    for f in SITES:
        w = weights[f] / wsum
        W0[0, idx[f]] = SHRINK * w * coefs[f]
        est_intercept += w * intercepts[f]
    b = np.array([AGE_MEAN + SHRINK * (est_intercept - AGE_MEAN)])
    return {"W0": W0, "b": b}
