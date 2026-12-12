import numpy as np

# Hand-set linear model of current smoking from blood DNA methylation (450K beta values).
# Each informative CpG gets: direction (-1 = hypomethylated in smokers, +1 = hypermethylated),
# a strength (prior belief in effect size / replication across EWAS of smoking, e.g. Zeilinger 2013,
# Joehanes 2016, Shenker 2013, Elliott 2014), and the 1st/99th percentile range from TASK.md, used
# to put every site on a comparable scale (range/4 ~ one SD).
# Age-panel sites (ELOVL2, FHL2, KLF14, EDARADD, TRIM59, ...) get zero weight.

# name: (direction, strength, p1, p99)
SITES = {
    # AHRR (chr5p15) -- the strongest and most replicated smoking marker
    "cg05575921": (-1, 3.0, 0.50, 0.89),
    "cg23576855": (-1, 1.2, 0.33, 0.84),
    "cg21161138": (-1, 0.8, 0.58, 0.83),
    "cg25648203": (-1, 0.5, 0.69, 0.91),
    "cg26703534": (-1, 0.5, 0.54, 0.72),
    "cg14817490": (-1, 0.4, 0.11, 0.37),
    "cg03991871": (-1, 0.4, 0.76, 0.96),
    # 2q37.1 intergenic cluster (near ALPPL2)
    "cg21566642": (-1, 2.0, 0.28, 0.57),
    "cg01940273": (-1, 1.5, 0.45, 0.74),
    "cg05951221": (-1, 1.5, 0.22, 0.51),
    "cg03329539": (-1, 0.6, 0.28, 0.48),
    "cg27241845": (-1, 0.4, 0.56, 0.78),
    # F2RL3
    "cg03636183": (-1, 1.5, 0.46, 0.78),
    # 6p21.33 intergenic
    "cg06126421": (-1, 1.5, 0.50, 0.90),
    "cg24859433": (-1, 0.5, 0.78, 0.94),
    "cg15342087": (-1, 0.5, 0.78, 0.93),
    # GPR15
    "cg19859270": (-1, 1.2, 0.85, 0.97),
    # GFI1
    "cg09935388": (-1, 1.2, 0.46, 0.92),
    "cg12876356": (-1, 1.0, 0.44, 0.93),
    "cg18146737": (-1, 1.0, 0.52, 0.97),
    "cg18316974": (-1, 0.8, 0.61, 0.97),
    # PRSS23
    "cg11660018": (-1, 0.8, 0.44, 0.66),
    # MYO1G -- hypermethylated in smokers
    "cg22132788": (+1, 0.8, 0.76, 0.98),
    "cg12803068": (+1, 0.8, 0.62, 0.98),
    # smaller, replicated hypomethylation signals
    "cg02657160": (-1, 0.4, 0.86, 0.95),   # CPOX
    "cg19572487": (-1, 0.4, 0.41, 0.66),   # RARA
    "cg25949550": (-1, 0.4, 0.04, 0.13),   # CNTNAP2
    "cg04885881": (-1, 0.3, 0.32, 0.63),   # 1p36.22
    "cg26271591": (-1, 0.3, 0.29, 0.54),   # NFE2L2
    "cg11231349": (-1, 0.3, 0.73, 0.92),   # NOS1AP
    "cg21611682": (-1, 0.3, 0.42, 0.66),   # LRP5
    "cg01528542": (-1, 0.2, 0.59, 0.81),   # 12q21
}

# Threshold: score 0 sits a little below the midpoint of each site's training range
# (~45% of the way from the never-smoker end), since never smokers cluster at the
# never-smoker end and lighter smokers are only partly shifted.
BIAS = 4.0


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    offset = 0.0
    for name, (d, s, lo, hi) in SITES.items():
        if name not in idx:
            continue
        scale = (hi - lo) / 4.0
        center = (hi + lo) / 2.0
        coef = d * s / scale
        w[idx[name]] += coef
        offset -= coef * center
    pos = classes.index("current_smoker")
    neg = 1 - pos
    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    # split score symmetrically between the two logits
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b[pos] = (offset + BIAS) / 2.0
    b[neg] = -(offset + BIAS) / 2.0
    return {"W0": W0, "b": b}
