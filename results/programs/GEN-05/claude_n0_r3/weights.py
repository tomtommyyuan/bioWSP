import numpy as np

# Hand-set model: score = logit(ld_retained) - logit(ld_not_retained).
#
# Core idea: r^2 between two biallelic variants is bounded by their allele
# frequencies in the SAME haplotypes.  With minor-allele frequencies p1, p2 the
# maximum attainable r^2 is exp(-|logit p1 - logit p2|) (both phases considered,
# minor alleles must travel together).  So African r^2 >= 0.8 REQUIRES
# |logit maf_target_index - logit maf_target_tag| <= ~0.223.  The target MAFs
# are given, so this bound is computed (approximately, with ReLU hinges) and
# used as a near-hard filter; inside the feasible band the score is graded by
# how closely the frequencies match, by European r^2, by physical distance
# (African haplotypes are shorter) and by population frequency shifts.

# Assumed raw scale of the standardized target MAFs (common variants roughly
# uniform on [0.03, 0.5]: mean ~0.265, sd ~0.136).
MAF_T_MU = 0.265
MAF_T_SD = 0.136

# Linear approximation of p(1-p) over p in [0.03, 0.5]  (q ~ dp / dlogit).
Q_A = 0.015
Q_B = 0.65

# Hinges on L = |d maf| / q  (~ |d logit maf|), and penalty slope per raw unit.
# 0.223 = -ln(0.8) is the exact feasibility bound.
# Gentle slopes inside the feasible band, a very steep wall just past 0.223
# (pairs beyond it cannot reach r^2 0.8, whatever their haplotypes).
HINGES = [(0.0, 20.0), (0.10, 20.0), (0.23, 500.0), (0.32, 300.0)]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("ld_retained")
    neg = classes.index("ld_not_retained")

    W0 = np.zeros((2, n))
    b = np.zeros(2)

    lin = {
        "source_r2": 0.70,            # tighter European LD -> shared haplotype
        "log1p_distance_bp": -0.80,   # African LD decays faster with distance
        "abs_af_shift_index": -0.15,  # differentiated variants: haplotypes diverge
        "abs_af_shift_tag": -0.15,
        "maf_target_index": -0.05,    # older (common in Africa) -> more recombined
        "maf_target_tag": -0.05,
        "is_transition_index": -0.03, # recurrent (CpG) mutations can break LD
        "is_transition_tag": -0.03,
    }
    for f, w in lin.items():
        W0[pos, idx[f]] = w
    b[pos] = 0.5

    rows, outw, bias = [], [], []

    def unit(weights, b1, w_out):
        r = np.zeros(n)
        for f, w in weights.items():
            r[idx[f]] += w
        rows.append(r)
        bias.append(b1)
        outw.append(w_out)

    # Frequency-matching hinges: relu(s * dmaf - c * q(pbar)).
    s_sd = MAF_T_SD
    for c, w in HINGES:
        for s in (1.0, -1.0):
            unit(
                {
                    "maf_target_index": s * s_sd - c * Q_B * s_sd / 2.0,
                    "maf_target_tag": -s * s_sd - c * Q_B * s_sd / 2.0,
                },
                -c * (Q_A + Q_B * MAF_T_MU),
                -w,
            )

    # Alleles coupled in Europe (small source af difference) should stay
    # coupled: penalize a large target af difference for those pairs only
    # (repulsion pairs have large source difference and switch the unit off).
    unit(
        {"abs_af_difference_target": 1.0, "abs_af_difference_source": -3.0},
        -3.0 * 0.4 + 0.2,
        -1.0,
    )

    # Extra penalty for long-range pairs.
    unit({"log1p_distance_bp": 1.0}, -0.5, -0.6)

    # Pairs at the very top of European r^2 (r^2 ~ 1) get a small extra boost.
    unit({"source_r2": 1.0}, -0.9, 0.4)

    H = len(rows)
    W1 = np.array(rows)
    b1 = np.array(bias)
    W2 = np.zeros((2, H))
    W2[pos] = np.array(outw)
    W2[neg] = 0.0

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
