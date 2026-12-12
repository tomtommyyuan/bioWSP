import numpy as np

# Hand-set weights (no fitting). Score = logit(retained) - logit(not retained).
#
# Main ideas:
#  1. Frequency bound on r^2 (exact, because African r^2 and African frequencies come from the same
#     haplotypes): for coupled minor alleles with frequencies p <= q, r^2 <= p(1-q) / (q(1-p)).
#     r^2 >= 0.8 therefore needs |logit p - logit q| <= ~0.22, i.e. |p - q| <= ~0.22 p(1-p).
#     In standardized units (assumed African MAF scale: mean ~0.275, sd ~0.135, from the
#     percentiles in TASK.md: 1st pct ~0.05, 99th pct ~0.5) that tolerance is
#         T(zbar) ~= 0.275 + 0.12 * zbar     (zbar = mean standardized African MAF)
#     A ladder of ReLU "wedges" relu(|dz| - k * T(zbar)) penalizes the MAF gap relative to
#     that tolerance, so the same gap counts more for rarer variants.
#  2. African LD decays over shorter distances (older population, more recombination
#     history): closer pairs keep LD.
#  3. Higher European r^2 -> more likely the two alleles still sit on one shared haplotype.
#  4. Large frequency shifts between populations and recurrent-mutation-prone transitions
#     weakly erode LD.

PARAMS = dict(
    w_r2=0.9,
    w_dist=-0.8,
    w_dmaf_t=-20.0,          # plain |dz| of African MAFs
    T0=0.25,                 # tolerance intercept (z units)
    T1=0.10,                 # tolerance slope per unit zbar
    ladder=((0.5, -10.0), (1.0, -24.0)),
    w_daf_t=-0.5,
    w_dmaf_s=-0.3,
    w_shift=-0.15,
    w_ts=-0.08,
)


def build(features, classes, params=None):
    p = dict(PARAMS)
    if params:
        p.update(params)
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("ld_retained")
    neg = 1 - pos

    w = np.zeros(n)
    w[idx["source_r2"]] = p["w_r2"]
    w[idx["log1p_distance_bp"]] = p["w_dist"]
    w[idx["abs_af_difference_target"]] = p["w_daf_t"]
    w[idx["abs_af_shift_index"]] = p["w_shift"]
    w[idx["abs_af_shift_tag"]] = p["w_shift"]
    w[idx["is_transition_index"]] = p["w_ts"]
    w[idx["is_transition_tag"]] = p["w_ts"]

    ti, tt = idx["maf_target_index"], idx["maf_target_tag"]
    si, st = idx["maf_source_index"], idx["maf_source_tag"]

    rows, bias, outw = [], [], []

    def unit(coefs, b0, wout):
        r = np.zeros(n)
        for j, c in coefs:
            r[j] = c
        rows.append(r)
        bias.append(b0)
        outw.append(wout)

    # |African MAF difference|
    unit([(ti, 1.0), (tt, -1.0)], 0.0, p["w_dmaf_t"])
    unit([(ti, -1.0), (tt, 1.0)], 0.0, p["w_dmaf_t"])
    # relative ladder: relu(+-(zi - zt) - k*(T0 + T1*(zi+zt)/2))
    for k, wk in p["ladder"]:
        a = k * p["T1"] / 2.0
        c = k * p["T0"]
        unit([(ti, 1.0 - a), (tt, -1.0 - a)], -c, wk)
        unit([(ti, -1.0 - a), (tt, 1.0 - a)], -c, wk)
    # |European MAF difference|
    unit([(si, 1.0), (st, -1.0)], 0.0, p["w_dmaf_s"])
    unit([(si, -1.0), (st, 1.0)], 0.0, p["w_dmaf_s"])

    W1 = np.array(rows)
    b1 = np.array(bias)
    h = np.array(outw)
    H = len(h)

    W0 = np.zeros((2, n))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    W2 = np.zeros((2, H))
    W2[pos] = h / 2
    W2[neg] = -h / 2
    return {
        "W0": W0,
        "b": np.zeros(2),
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
