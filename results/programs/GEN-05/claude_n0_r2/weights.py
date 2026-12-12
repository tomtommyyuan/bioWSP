"""Hand-set model: does a European tag pair (r^2 >= 0.8) stay at r^2 >= 0.8 in African haplotypes?

All weights are written by hand. Units are designed in *raw* feature space (frequencies,
r^2, log bp) using rough guesses of each feature's training mean / SD, inferred from the
standardized percentiles given in TASK.md, then converted to the standardized inputs.
"""
import numpy as np

# Guessed raw mean and SD of each input (from the percentile table in TASK.md).
#   source_r2: 1st pct ~0.805, 99th ~1.0             -> mu 0.917, sd 0.0615
#   af_*: alt-allele freq spanning ~0.01..0.99         -> mu ~0.41, sd ~0.26
#   maf_source: ~0.02..0.5                             -> mu 0.286, sd 0.138
#   maf_target: ~0.04..0.49 (pairs must be common)     -> mu 0.265, sd 0.135
#   abs_af_difference_source: 0 at -0.40 sd, heavy tail -> mu 0.06, sd 0.15
#   abs_af_difference_target: 0 at -0.81 sd            -> mu 0.105, sd 0.13
#   abs_af_shift_*: 0 at ~-1.3 sd                      -> mu 0.12, sd 0.092
#   log1p_distance_bp: ~180 bp .. ~150 kb              -> mu 9.5, sd 1.4
RAW_STATS = {
    "source_r2": (0.917, 0.0615),
    "af_source_index": (0.42, 0.254),
    "af_source_tag": (0.42, 0.254),
    "maf_source_index": (0.286, 0.138),
    "maf_source_tag": (0.286, 0.138),
    "abs_af_difference_source": (0.06, 0.15),
    "af_target_index": (0.408, 0.263),
    "af_target_tag": (0.408, 0.263),
    "maf_target_index": (0.265, 0.135),
    "maf_target_tag": (0.265, 0.135),
    "abs_af_difference_target": (0.105, 0.13),
    "abs_af_shift_index": (0.12, 0.092),
    "abs_af_shift_tag": (0.12, 0.092),
    "log1p_distance_bp": (9.5, 1.4),
    "is_transition_index": (0.67, 0.47),
    "is_transition_tag": (0.69, 0.46),
}


def _raw_linear(features, coefs, const=0.0):
    """Turn sum_f coefs[f]*raw_f + const into (w, c) acting on standardized x."""
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    c = float(const)
    for f, a in coefs.items():
        mu, sd = RAW_STATS[f]
        w[idx[f]] += a * sd
        c += a * mu
    return w, c


def build(features, classes):
    n = len(features)
    cls = {c: i for i, c in enumerate(classes)}
    pos, neg = cls["ld_retained"], cls["ld_not_retained"]

    # ---------------- linear part (standardized units, per SD) ----------------
    lin = {
        "source_r2": 0.70,           # r^2 = 1 in EUR (identical haplotypes) survives far more often
        "log1p_distance_bp": -0.90,  # African LD blocks are short: distance is the main killer
        "abs_af_shift_index": -0.10,  # strongly differentiated variants: different haplotype history
        "abs_af_shift_tag": -0.10,
        "is_transition_index": -0.03,  # CpG transitions recur, which can break LD
        "is_transition_tag": -0.03,
    }
    idx = {f: i for i, f in enumerate(features)}
    w_pos = np.zeros(n)
    for f, a in lin.items():
        w_pos[idx[f]] = a

    # ---------------- hidden units: the r^2 ceiling set by African frequencies ----------------
    # For two variants with MAFs p<q, max attainable r^2 = p(1-q) / (q(1-p)), i.e.
    # ln r2max = -(logit q - logit p) ~= -|q - p| / v, with v ~= m(1-m), m the mean MAF.
    # r^2 >= 0.8 is impossible once |dlogit| > 0.223. v is approximated linearly:
    # v ~= 0.025 + 0.5*m = 0.025 + 0.25*(p_i + p_t).
    units = []  # (raw coefs, raw const, output weight on the "retained" logit)
    pi, pt = "maf_target_index", "maf_target_tag"
    for c_thr, wt in [(0.0, -30.0), (0.12, -60.0), (0.28, -800.0)]:
        for sgn in (+1.0, -1.0):
            coefs = {pt: sgn - 0.25 * c_thr, pi: -sgn - 0.25 * c_thr}
            units.append((coefs, -0.025 * c_thr, wt))

    # Oriented version for pairs in coupling (alt allele with alt allele) in Europe:
    # abs_af_difference_source ~0 there, so the African alt-allele frequencies must match
    # too (catches alleles that straddle 0.5 in Africa, which the MAF check misses).
    # Pairs in repulsion have a large source difference and are switched off by -2.5*D_s.
    # Same frequency-scaled ceiling as above, applied to the oriented alt-allele difference.
    c_thr = 0.28
    units.append(({"abs_af_difference_target": 1.0, "abs_af_difference_source": -2.5,
                   pi: -0.25 * c_thr, pt: -0.25 * c_thr},
                  -0.025 * c_thr, -200.0))

    H = len(units)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for k, (coefs, const, wt) in enumerate(units):
        w, c = _raw_linear(features, coefs, const)
        W1[k] = w
        b1[k] = c
        W2[pos, k] = wt

    W0 = np.zeros((2, n))
    W0[pos] = w_pos
    b = np.zeros(2)
    b[pos] = -0.5

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
