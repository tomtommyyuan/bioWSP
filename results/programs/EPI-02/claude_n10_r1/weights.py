import numpy as np

# Typical beta range (1st, 99th percentile of training samples) from TASK.md, used only to put
# every site on a comparable scale and to centre it.
RANGES = {
    "cg05575921": (0.50, 0.89), "cg21566642": (0.28, 0.57), "cg01940273": (0.45, 0.74),
    "cg05951221": (0.22, 0.51), "cg03329539": (0.28, 0.48), "cg27241845": (0.56, 0.78),
    "cg03636183": (0.46, 0.78), "cg06126421": (0.50, 0.90), "cg24859433": (0.78, 0.94),
    "cg15342087": (0.78, 0.93), "cg19859270": (0.85, 0.97), "cg09935388": (0.46, 0.92),
    "cg12876356": (0.44, 0.93), "cg18146737": (0.52, 0.97), "cg18316974": (0.61, 0.97),
    "cg23576855": (0.33, 0.84), "cg21161138": (0.58, 0.83), "cg25648203": (0.69, 0.91),
    "cg26703534": (0.54, 0.72), "cg14817490": (0.11, 0.37), "cg11660018": (0.44, 0.66),
    "cg19572487": (0.41, 0.66), "cg01528542": (0.59, 0.81), "cg23161492": (0.13, 0.37),
    "cg25949550": (0.04, 0.13), "cg21322436": (0.19, 0.31), "cg02657160": (0.86, 0.95),
    "cg21611682": (0.42, 0.66), "cg26271591": (0.29, 0.54), "cg22132788": (0.76, 0.98),
    "cg12803068": (0.62, 0.98), "cg04885881": (0.32, 0.63), "cg11231349": (0.73, 0.92),
    "cg19283806": (0.23, 0.49),
}

# Signed weights: negative = lower methylation in current smokers (most smoking CpGs),
# positive = higher methylation in smokers (MYO1G). Magnitudes reflect the strength and
# replicability of each association in the large blood EWAS (Zeilinger 2013, Joehanes 2016, etc.).
WEIGHTS = {
    # AHRR
    "cg05575921": -3.0, "cg23576855": -1.2, "cg21161138": -0.8, "cg25648203": -0.5,
    "cg26703534": -0.5, "cg14817490": -0.4,
    # 2q37.1 (ALPPL2 region)
    "cg21566642": -2.0, "cg05951221": -1.5, "cg01940273": -1.5, "cg03329539": -0.6,
    "cg27241845": -0.4,
    # F2RL3
    "cg03636183": -1.5,
    # 6p21.33
    "cg06126421": -1.5, "cg24859433": -0.6, "cg15342087": -0.6,
    # GPR15
    "cg19859270": -1.0,
    # GFI1
    "cg09935388": -0.8, "cg12876356": -0.6, "cg18146737": -0.6, "cg18316974": -0.6,
    # others
    "cg11660018": -0.5, "cg19572487": -0.4, "cg01528542": -0.3, "cg23161492": -0.3,
    "cg25949550": -0.4, "cg21322436": -0.3, "cg02657160": -0.2, "cg21611682": -0.2,
    "cg26271591": -0.2, "cg04885881": -0.2, "cg11231349": -0.2, "cg19283806": -0.2,
    # MYO1G (hypermethylated in smokers)
    "cg22132788": +0.6, "cg12803068": +0.8,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    pos = cidx["current_smoker"]
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    total = sum(abs(w) for w in WEIGHTS.values())
    for f, w in WEIGHTS.items():
        lo, hi = RANGES[f]
        span = hi - lo
        mid = 0.5 * (lo + hi)
        coef = (w / total) * 4.0 / span  # per unit of the site's typical range
        W0[pos, idx[f]] += coef
        b[pos] -= coef * mid
    return {"W0": W0, "b": b}
