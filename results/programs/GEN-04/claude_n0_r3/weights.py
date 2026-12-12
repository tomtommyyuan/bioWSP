"""Hand-set model: expected South Asian replication Z under a power model.

Score ~ log E|Z_target| where
    E|Z_target| ~ |Z_disc| * sqrt(maf_t(1-maf_t) / maf_d(1-maf_d)) * sqrt(N_t / N_d)
plus small corrections for LD transferability. Logs of standardized inputs are
built from ReLU hinges (piecewise-linear interpolation of a known function on a
fixed knot grid, after mapping standardized values back to approximate raw
values with prior guesses of each feature's mean/sd). Nothing is fitted.
"""
import numpy as np

# Prior guesses for raw scale of standardized inputs (derived from the
# percentile table in TASK.md: GW-significance floor |Z|~5.5 at the 1st pct,
# MAF ranging ~0 .. 0.5 between the 1st and 99th pct).
Z_MEAN, Z_SD = 9.7, 6.0
MAF_D_MEAN, MAF_D_SD = 0.185, 0.155
MAF_T_MEAN, MAF_T_SD = 0.180, 0.160

Z_KNOTS = [5.0, 6.0, 8.0, 10.0, 13.0, 17.0, 22.0, 30.0, 40.0, 55.0, 75.0,
           100.0, 140.0, 200.0, 300.0]
MAF_KNOTS = [0.005, 0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.22, 0.30, 0.40, 0.50]


def _hinges(raw_knots, fn, mean, sd, scale):
    """Return (knots_in_std_units, hinge_weights) so that
    sum_k w_k * relu(s - k_s) == scale*fn(raw) - const (piecewise linear,
    flat below the first knot)."""
    raw = np.asarray(raw_knots, float)
    ks = (raw - mean) / sd
    vals = scale * fn(raw)
    slopes = np.diff(vals) / np.diff(ks)          # slope per std unit per segment
    slopes = np.append(slopes, slopes[-1])        # continue last slope
    w = np.diff(np.concatenate([[0.0], slopes]))  # change of slope at each knot
    return ks, w


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    D = len(features)
    units = []  # (feature_index, knot_std, out_weight)

    def add(feat, raw_knots, fn, mean, sd, scale):
        ks, w = _hinges(raw_knots, fn, mean, sd, scale)
        for k, wk in zip(ks, w):
            units.append((idx[feat], k, wk))

    lpq = lambda m: np.log(m * (1.0 - m))
    # log of discovery |Z|
    add("abs_z_discovery", Z_KNOTS, np.log, Z_MEAN, Z_SD, 1.0)
    # + 0.5 log(pq) in target: power from South Asian allele frequency
    add("maf_target_marginal", MAF_KNOTS, lpq, MAF_T_MEAN, MAF_T_SD, 0.5)
    # - 0.5 log(pq) in discovery (hedged to 0.4): same Z from a rarer EUR
    # allele means a larger per-allele effect
    add("maf_discovery", MAF_KNOTS, lpq, MAF_D_MEAN, MAF_D_SD, -0.4)

    H = len(units)
    W1 = np.zeros((H, D))
    b1 = np.zeros(H)
    w_out = np.zeros(H)
    for h, (fi, k, wk) in enumerate(units):
        W1[h, fi] = 1.0
        b1[h] = -k
        w_out[h] = wk

    # Linear terms (per standardized unit)
    lin = np.zeros(D)
    lin[idx["log_effective_n_ratio"]] = -0.12   # bigger EUR/SAS size ratio -> less power
    lin[idx["log10_n_target"]] = 0.12           # more SAS participants -> more power
    lin[idx["abs_af_difference"]] = -0.10       # frequency/LD divergence -> poorer tagging
    lin[idx["n_significant_within_1mb"]] = 0.03 # strong, dense loci
    lin[idx["ld_tag_count_r2_80"]] = 0.03       # well-tagged haplotypes transfer better

    c1 = classes.index("replicated")
    c0 = 1 - c1
    W0 = np.zeros((2, D))
    W0[c1] = lin / 2
    W0[c0] = -lin / 2
    W2 = np.zeros((2, H))
    W2[c1] = w_out / 2
    W2[c0] = -w_out / 2
    b = np.zeros(2)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
