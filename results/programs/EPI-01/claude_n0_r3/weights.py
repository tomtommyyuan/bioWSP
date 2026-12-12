import numpy as np

# Age-associated CpGs in blood (from the literature: ELOVL2, FHL2, KLF14, TRIM59,
# C1orf132/MIR29B2CHG, EDARADD, PDE4C, ASPA, ITGA2B, OTUD7A, CCDC102B, NHLRC1, ...).
# For each: (direction of change with age, prior guess of |Pearson r| with age,
#            1st and 99th percentile of beta in the training samples from TASK.md).
MARKERS = {
    # site:        (sign, r,    p01,  p99)
    "cg16867657": (+1, 0.92, 0.39, 0.80),  # ELOVL2
    "cg24724428": (+1, 0.89, 0.09, 0.45),  # ELOVL2
    "cg21572722": (+1, 0.86, 0.32, 0.56),  # ELOVL2
    "cg22454769": (+1, 0.86, 0.26, 0.75),  # FHL2
    "cg06639320": (+1, 0.84, 0.30, 0.67),  # FHL2
    "cg07553761": (+1, 0.83, 0.14, 0.46),  # TRIM59
    "cg10501210": (-1, 0.83, 0.33, 0.96),  # C1orf132 / MIR29B2CHG
    "cg14361627": (+1, 0.80, 0.10, 0.36),  # KLF14
    "cg08097417": (+1, 0.80, 0.12, 0.31),  # KLF14
    "cg07955995": (+1, 0.72, 0.02, 0.18),  # KLF14
    "cg19283806": (-1, 0.78, 0.15, 0.50),  # CCDC102B
    "cg17861230": (+1, 0.78, 0.14, 0.45),  # PDE4C
    "cg22736354": (+1, 0.76, 0.20, 0.42),  # NHLRC1
    "cg23606718": (+1, 0.76, 0.06, 0.29),  # FAM123C
    "cg09809672": (-1, 0.74, 0.36, 0.73),  # EDARADD
    "cg06784991": (+1, 0.72, 0.17, 0.37),  # ZYG11A
    "cg04875128": (+1, 0.70, 0.02, 0.45),  # OTUD7A
    "cg02228185": (-1, 0.70, 0.57, 0.92),  # ASPA
    "cg00481951": (+1, 0.70, 0.13, 0.36),  # SST
    "cg25478614": (+1, 0.62, 0.32, 0.54),  # SST
    "cg07547549": (+1, 0.70, 0.27, 0.62),  # SLC12A5
    "cg21296230": (+1, 0.65, 0.12, 0.37),  # GREM1
    "cg25809905": (-1, 0.60, 0.49, 0.78),  # ITGA2B
    "cg04208403": (-1, 0.58, 0.48, 0.67),  # ZNF423
    "cg18473521": (+1, 0.55, 0.39, 0.77),  # HOXC4
}

AGE_MEAN = 44.6
AGE_SD = 21.3
SHRINK = 0.95  # mild shrinkage of the combined estimate toward the mean age


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    W0 = np.zeros((1, n))
    total_w = 0.0
    const = 0.0
    for site, (sign, r, p01, p99) in MARKERS.items():
        if site not in idx:
            continue
        mid = 0.5 * (p01 + p99)
        half = 0.5 * (p99 - p01)
        # half-range of beta / SD of beta: ~1.69 for an age-like (flat, skewed)
        # distribution, rising toward 2.33 (normal) as noise grows
        c = 1.69 + 0.64 * (1.0 - r * r)
        # mid-range beta corresponds to ~ age 52 (mid of 1st..99th age pct)
        # for clean markers, closer to the mean age for noisy ones
        a_mid = AGE_MEAN + 7.0 * r * r
        # per-marker calibrated age estimate: a_mid + sign*(x-mid)*k
        k = c * AGE_SD / (half * r)
        # inverse-variance weight: error SD ~ AGE_SD*sqrt(1-r^2)/r
        w = r * r / (1.0 - r * r)
        W0[0, idx[site]] += w * sign * k
        const += w * (a_mid - sign * mid * k)
        total_w += w
    W0 /= total_w
    const /= total_w
    # shrink toward the mean age
    W0 *= SHRINK
    b = np.array([AGE_MEAN + SHRINK * (const - AGE_MEAN)])
    return {"W0": W0, "b": b}
