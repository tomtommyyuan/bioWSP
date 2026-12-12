import numpy as np

# Hand-set linear smoking score from well-replicated blood methylation smoking markers
# (Joehanes 2016 meta-analysis, Zeilinger 2013, Shenker 2013, Guida 2015, Elliott 2014).
#
# Each entry: CpG -> (direction, weight, (p1, p99) from the TASK.md table).
# direction -1: site loses methylation in current smokers; +1: gains methylation.
# Each site is standardized with center = midpoint of its 1st-99th percentile range and
# scale = range / 4.65 (approx. SD if roughly normal), so weights are in "per-SD" units.
MARKERS = {
    # AHRR - the strongest and most replicated smoking marker
    "cg05575921": (-1, 3.0, (0.50, 0.89)),
    "cg23576855": (-1, 1.0, (0.33, 0.84)),
    "cg21161138": (-1, 0.6, (0.58, 0.83)),
    "cg25648203": (-1, 0.5, (0.69, 0.91)),
    "cg26703534": (-1, 0.5, (0.54, 0.72)),
    "cg14817490": (-1, 0.3, (0.11, 0.37)),
    # 2q37.1 cluster
    "cg21566642": (-1, 2.0, (0.28, 0.57)),
    "cg01940273": (-1, 1.5, (0.45, 0.74)),
    "cg05951221": (-1, 1.5, (0.22, 0.51)),
    "cg03329539": (-1, 0.5, (0.28, 0.48)),
    "cg27241845": (-1, 0.3, (0.56, 0.78)),
    # F2RL3
    "cg03636183": (-1, 1.5, (0.46, 0.78)),
    # GPR15
    "cg19859270": (-1, 1.2, (0.85, 0.97)),
    # 6p21.33
    "cg06126421": (-1, 1.5, (0.50, 0.90)),
    "cg24859433": (-1, 0.5, (0.78, 0.94)),
    "cg15342087": (-1, 0.5, (0.78, 0.93)),
    # GFI1
    "cg09935388": (-1, 1.0, (0.46, 0.92)),
    "cg12876356": (-1, 0.8, (0.44, 0.93)),
    "cg18146737": (-1, 0.8, (0.52, 0.97)),
    "cg18316974": (-1, 0.6, (0.61, 0.97)),
    # MYO1G - hypermethylated in smokers
    "cg12803068": (+1, 1.0, (0.62, 0.98)),
    "cg22132788": (+1, 0.5, (0.76, 0.98)),
    # other replicated, weaker markers
    "cg11660018": (-1, 0.5, (0.44, 0.66)),  # PRSS23
    "cg19572487": (-1, 0.3, (0.41, 0.66)),  # RARA
    "cg25949550": (-1, 0.3, (0.04, 0.13)),  # CNTNAP2
    "cg01528542": (-1, 0.2, (0.59, 0.81)),
    "cg11231349": (-1, 0.2, (0.73, 0.92)),  # NOS1AP
    "cg26271591": (-1, 0.2, (0.29, 0.54)),  # NFE2L2
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    pos, neg = ci["current_smoker"], ci["never_smoker"]

    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    bias = 0.0
    for cpg, (d, w, (lo, hi)) in MARKERS.items():
        if cpg not in idx:
            continue
        center = 0.5 * (lo + hi)
        scale = (hi - lo) / 4.65
        coef = d * w / scale
        W0[pos, idx[cpg]] += coef
        bias -= coef * center
    # Training cohort is ~69% smokers, so the range midpoint sits on the smoker side;
    # shift the threshold slightly so that only clearly low-AHRR-like profiles are called smokers.
    total_w = sum(w for (_, w, _) in MARKERS.values())
    b[pos] = bias - 0.15 * total_w
    return {"W0": W0, "b": b}
