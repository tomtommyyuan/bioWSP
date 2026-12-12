"""Hand-set model: does a European tag pair (r^2 >= 0.8) stay at r^2 >= 0.8 in African haplotypes?

Core idea: for two biallelic variants with marginal frequencies p, q, the largest r^2 they can reach is
    r2_max = exp(-| |logit p| - |logit q| |)   (best phase)  =  exp(-|logit m1 - logit m2|) on minor-allele freqs.
So African r^2 >= 0.8 is *impossible* unless |logit maf_t,index - logit maf_t,tag| <= ln(1.25) = 0.223.
The hidden layer builds soft step functions of that log-odds gap from the (de-standardized) target MAFs,
using  logit-gap ~= |m1 - m2| / s(mbar),  s(m) = m(1-m) ~= 0.04 + 0.5 m  on m in [0.05, 0.5].
Pairs violating the bound are pushed to the bottom; pairs inside it are ranked by how much slack they have,
by European r^2, and by physical distance (African LD decays much faster).

No fitting: all constants below are hand-chosen (scales estimated from the percentile table in TASK.md).
"""
import numpy as np

# Guessed standardization of the raw quantities (from TASK.md percentile table):
# target MAF looks ~Uniform[0.05, 0.5] -> mean 0.275, sd 0.13
MU_MAF_T, SD_MAF_T = 0.275, 0.13
# target alt-allele freq: 1st..99th pct ~0.06..0.94 at z=-1.44..2.14 -> sd 0.246, mean 0.414
MU_AF_T, SD_AF_T = 0.414, 0.246
# |af diff| in source: zero at z~-0.40, 99th pct (~0.5) at z=4.48 -> sd ~0.10, mean ~0.04
MU_DS, SD_DS = 0.04, 0.10

# s(mbar) ~= S0 + S1 * mbar   (linear stand-in for mbar(1-mbar))
S0, S1 = 0.04, 0.5

# (threshold on log-odds gap, penalty weight) for the MAF-based r^2_max bound; 0.223 = hard bound for r^2 0.8
MAF_STEPS = [
    (0.04, 0.4),
    (0.09, 0.5),
    (0.15, 0.7),
    (0.20, 0.8),
    (0.25, 4.0),
    (0.30, 3.0),
    (0.40, 3.0),
]
EPS_MAF = 0.004  # width (raw MAF units) of each soft step

# coupling-phase check on alt-allele freqs (catches frequencies straddling 0.5 in Africa),
# gated off for pairs that are in repulsion in Europe (large source |af diff|)
COUP_C, COUP_G, COUP_W, EPS_COUP = 0.15, 3.0, 2.5, 0.01

LINEAR = {
    "source_r2": 0.6,
    "log1p_distance_bp": -0.8,
    "maf_target_index": -0.1,
    "maf_target_tag": -0.1,
    "abs_af_difference_target": -0.1,
    "abs_af_shift_index": -0.05,
    "abs_af_shift_tag": -0.05,
    "is_transition_index": -0.03,
    "is_transition_tag": -0.03,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("ld_retained")

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for name, w in LINEAR.items():
        W0[pos, idx[name]] = w

    rows, biases, outw = [], [], []

    def add_step(coef, const, eps, weight):
        # step(a) ~= relu(a/eps) - relu(a/eps - 1), contributes -weight * step to the score
        r = coef / eps
        rows.append(r.copy()); biases.append(const / eps); outw.append(-weight)
        rows.append(r.copy()); biases.append(const / eps - 1.0); outw.append(+weight)

    mi, mt = idx["maf_target_index"], idx["maf_target_tag"]
    ai, at = idx["af_target_index"], idx["af_target_tag"]
    ds = idx["abs_af_difference_source"]

    # s(mbar) = S0 + S1*(MU + SD*(zi+zt)/2)
    s_const = S0 + S1 * MU_MAF_T
    s_coef = S1 * SD_MAF_T / 2.0

    for c, w in MAF_STEPS:
        for sign in (1.0, -1.0):
            coef = np.zeros(n)
            coef[mi] = sign * SD_MAF_T - c * s_coef
            coef[mt] = -sign * SD_MAF_T - c * s_coef
            add_step(coef, -c * s_const, EPS_MAF, w)

    for sign in (1.0, -1.0):
        coef = np.zeros(n)
        coef[ai] = sign * SD_AF_T
        coef[at] = -sign * SD_AF_T
        coef[mi] = -COUP_C * s_coef
        coef[mt] = -COUP_C * s_coef
        coef[ds] = -COUP_G * SD_DS
        const = -COUP_C * s_const - COUP_G * MU_DS
        add_step(coef, const, EPS_COUP, COUP_W)

    W1 = np.array(rows)
    b1 = np.array(biases)
    W2 = np.zeros((2, len(rows)))
    W2[pos] = np.array(outw)

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
