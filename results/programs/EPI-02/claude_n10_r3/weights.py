import numpy as np

# Hand-set linear smoking score from published blood EWAS of tobacco smoking
# (Zeilinger 2013, Joehanes 2016, Shenker 2013, Elliott 2014, Gao 2015 ...).
# Each entry: site -> (direction, confidence, p1, p99)
#   direction -1: lower methylation in current smokers (most smoking CpGs)
#   direction +1: higher methylation in current smokers
# The typical training range (p1..p99, from TASK.md) sets the scale, so each
# site contributes in standardized-like units; the confidence reflects how
# strong and how well replicated the association is in the literature.
SITES = {
    # AHRR (strongest, most replicated)
    "cg05575921": (-1, 3.0, 0.50, 0.89),
    "cg23576855": (-1, 1.5, 0.33, 0.84),
    "cg21161138": (-1, 1.0, 0.58, 0.83),
    "cg25648203": (-1, 0.7, 0.69, 0.91),
    "cg26703534": (-1, 0.7, 0.54, 0.72),
    "cg14817490": (-1, 0.5, 0.11, 0.37),
    # 2q37.1 intergenic cluster
    "cg21566642": (-1, 2.0, 0.28, 0.57),
    "cg01940273": (-1, 1.5, 0.45, 0.74),
    "cg05951221": (-1, 1.5, 0.22, 0.51),
    "cg03329539": (-1, 0.8, 0.28, 0.48),
    "cg27241845": (-1, 0.6, 0.56, 0.78),
    # 6p21.33 intergenic
    "cg06126421": (-1, 1.5, 0.50, 0.90),
    "cg24859433": (-1, 0.8, 0.78, 0.94),
    "cg15342087": (-1, 0.8, 0.78, 0.93),
    # F2RL3
    "cg03636183": (-1, 2.0, 0.46, 0.78),
    # GPR15
    "cg19859270": (-1, 1.5, 0.85, 0.97),
    # GFI1
    "cg09935388": (-1, 1.5, 0.46, 0.92),
    "cg12876356": (-1, 1.0, 0.44, 0.93),
    "cg18146737": (-1, 1.0, 0.52, 0.97),
    "cg18316974": (-1, 1.0, 0.61, 0.97),
    # other replicated hypomethylated loci
    "cg11660018": (-1, 1.0, 0.44, 0.66),   # PRSS23
    "cg25949550": (-1, 0.6, 0.04, 0.13),   # CNTNAP2
    "cg19572487": (-1, 0.5, 0.41, 0.66),   # RARA
    "cg02657160": (-1, 0.5, 0.86, 0.95),   # CPOX
    "cg26271591": (-1, 0.5, 0.29, 0.54),   # NFE2L2
    "cg19283806": (-1, 0.4, 0.23, 0.49),   # CCDC102B
    "cg21611682": (-1, 0.3, 0.42, 0.66),   # LRP5
    # hypermethylated in smokers
    "cg12803068": (+1, 1.0, 0.62, 0.98),   # MYO1G
    "cg22132788": (+1, 0.8, 0.76, 0.98),   # MYO1G
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cls = {c: i for i, c in enumerate(classes)}
    pos, neg = cls["current_smoker"], cls["never_smoker"]

    w = np.zeros(len(features))
    bias = 0.0
    for site, (d, conf, lo, hi) in SITES.items():
        if site not in idx:
            continue
        scale = (hi - lo) / 4.0          # ~ one standard deviation
        center = (lo + hi) / 2.0
        coef = d * conf / scale
        w[idx[site]] += coef
        bias -= coef * center

    W0 = np.zeros((2, len(features)))
    b = np.zeros(2)
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b[pos] = bias / 2.0
    b[neg] = -bias / 2.0
    return {"W0": W0, "b": b}
