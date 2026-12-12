import numpy as np

# Hand-set linear smoking score from blood methylation (no training).
#
# Each entry: site -> (direction, strength, lo, hi)
#   direction -1: site loses methylation in current smokers (most smoking CpGs)
#   direction +1: site gains methylation in current smokers
#   strength: prior effect size / reliability from the smoking-EWAS literature
#   lo, hi: 1st..99th percentile of the site in training samples (TASK.md);
#           used only to put sites on a comparable scale (per-range units).
SITES = {
    # AHRR - the most replicated and strongest smoking signal in blood
    "cg05575921": (-1, 3.0, 0.50, 0.89),
    "cg23576855": (-1, 1.0, 0.33, 0.84),
    "cg21161138": (-1, 0.6, 0.58, 0.83),
    "cg25648203": (-1, 0.5, 0.69, 0.91),
    "cg26703534": (-1, 0.4, 0.54, 0.72),
    "cg03991871": (-1, 0.3, 0.76, 0.96),
    "cg14817490": (-1, 0.3, 0.11, 0.37),
    # 2q37.1 intergenic cluster (ALPPL2 / near-AHRR-strength signal)
    "cg21566642": (-1, 2.0, 0.28, 0.57),
    "cg01940273": (-1, 1.5, 0.45, 0.74),
    "cg05951221": (-1, 1.5, 0.22, 0.51),
    "cg03329539": (-1, 0.3, 0.28, 0.48),
    "cg27241845": (-1, 0.2, 0.56, 0.78),
    # F2RL3
    "cg03636183": (-1, 1.5, 0.46, 0.78),
    # GPR15 (marks GPR15+ T cells expanded in smokers)
    "cg19859270": (-1, 1.0, 0.85, 0.97),
    # GFI1
    "cg09935388": (-1, 1.0, 0.46, 0.92),
    "cg18146737": (-1, 0.5, 0.52, 0.97),
    "cg12876356": (-1, 0.5, 0.44, 0.93),
    "cg18316974": (-1, 0.4, 0.61, 0.97),
    # 6p21.33 intergenic
    "cg06126421": (-1, 1.0, 0.50, 0.90),
    "cg24859433": (-1, 0.5, 0.78, 0.94),
    "cg15342087": (-1, 0.5, 0.78, 0.93),
    # MYO1G - gains methylation in smokers
    "cg12803068": (+1, 0.7, 0.62, 0.98),
    "cg22132788": (+1, 0.4, 0.76, 0.98),
    # Other replicated smoking loci (smaller effects)
    "cg11660018": (-1, 0.5, 0.44, 0.66),  # PRSS23
    "cg19572487": (-1, 0.3, 0.41, 0.66),  # RARA
    "cg25949550": (-1, 0.3, 0.04, 0.13),  # CNTNAP2
    "cg23161492": (-1, 0.2, 0.13, 0.37),  # ANPEP
    "cg21611682": (-1, 0.2, 0.42, 0.66),  # LRP5
    "cg02657160": (-1, 0.2, 0.86, 0.95),  # CPOX
    "cg26271591": (-1, 0.2, 0.29, 0.54),  # NFE2L2
}

# Where inside its [lo, hi] range a site is "neutral". Never smokers sit near the
# top of the range for hypomethylated sites, so a neutral point at 60% of the
# range makes typical never smokers score negative and typical smokers positive
# (the test cohort has few current smokers, so the cut is kept conservative).
NEUTRAL_FRAC = 0.6
SCALE = 0.5  # overall scale of the score (does not affect ranking)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("current_smoker")
    neg = classes.index("never_smoker")

    w = np.zeros(len(features))
    bias = 0.0
    for site, (d, s, lo, hi) in SITES.items():
        if site not in idx:
            continue
        rng = hi - lo
        coef = SCALE * d * s / rng
        # neutral point: for hypo sites near the upper part of the range,
        # for hyper sites near the lower part
        c = lo + (NEUTRAL_FRAC if d < 0 else 1.0 - NEUTRAL_FRAC) * rng
        w[idx[site]] = coef
        bias -= coef * c

    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    b[pos] = bias / 2
    b[neg] = -bias / 2
    return {"W0": W0, "b": b}
