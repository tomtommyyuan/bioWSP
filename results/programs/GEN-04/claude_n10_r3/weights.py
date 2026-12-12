"""Hand-set power model for EUR -> SAS replication of GWAS leads.

Idea: under a shared per-allele effect (in trait-SD units), the expected
non-centrality of the South Asian test is

    chi2_target ~= chi2_disc * (N_target / N_disc) * v_target / v_disc,
    v = 2 * maf * (1 - maf)

so log E[chi2_target] = 2 log|z_disc| + log v_target - log v_disc + log(N ratio).
Replication (same sign, Bonferroni-significant) is a monotone function of that
expected non-centrality, so ranking leads by it is (near) optimal.

The features are standardized raw values, so the hidden ReLU layer builds
piecewise-linear approximations of log|z|, log v_target and log v_disc after
undoing the standardization with scale guesses read off the percentile table in
TASK.md. Small linear terms add sample-size and LD/transferability priors.
"""
import numpy as np

# ---- de-standardization guesses (raw = mu + sd * s), from the percentile table ----
# abs_z: 1st pct ~ 5.5 (GW threshold 5.45), median ~ 7.3, 99th ~ 30
Z_MU, Z_SD = 9.1, 5.2
# maf_discovery: 1st pct ~ 0.003-0.005, 99th ~ 0.49
MD_MU, MD_SD = 0.183, 0.153
# maf_target_marginal: 1st pct ~ 0.005, 99th ~ 0.49
MT_MU, MT_SD = 0.182, 0.155

Z_KNOTS = [5.45, 6.5, 8, 10, 13, 17, 22, 28, 36, 46, 60, 80, 110, 150, 220, 320]
M_KNOTS = [0.003, 0.006, 0.012, 0.025, 0.05, 0.1, 0.17, 0.25, 0.35, 0.45, 0.5]

FREQ_EXP = 0.85   # slight shrink of the frequency-ratio term (LD / causal-variant mismatch)


def _pl_units(raw_knots, fn, mu, sd):
    """Return (standardized knots, slope increments) so that
    sum_k dslope_k * relu(s - s_k) interpolates fn(raw) piecewise linearly,
    constant below the first knot and with the last segment's slope beyond."""
    raw = np.asarray(raw_knots, float)
    s = (raw - mu) / sd
    y = fn(raw)
    slopes = np.diff(y) / np.diff(s)
    slopes = np.append(slopes, slopes[-1] if fn is not None else 0.0)
    dslope = np.diff(np.concatenate([[0.0], slopes]))
    return s, dslope


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    rep = classes.index("replicated")

    units = []  # (feature index, standardized knot, output weight)

    # 2 * log|z_disc|  (continue growing beyond last knot with log-slope)
    s, d = _pl_units(Z_KNOTS, lambda z: 2.0 * np.log(z), Z_MU, Z_SD)
    units += [(idx["abs_z_discovery"], sk, dk) for sk, dk in zip(s, d)]

    logv = lambda m: np.log(2.0 * m * (1.0 - m))
    # + log v_target ; flat above maf 0.5
    s, d = _pl_units(M_KNOTS, logv, MT_MU, MT_SD)
    d[-1] = -np.sum(d[:-1])  # make slope 0 above the last knot (maf can't exceed 0.5)
    units += [(idx["maf_target_marginal"], sk, FREQ_EXP * dk) for sk, dk in zip(s, d)]

    # - log v_disc
    s, d = _pl_units(M_KNOTS, logv, MD_MU, MD_SD)
    d[-1] = -np.sum(d[:-1])
    units += [(idx["maf_discovery"], sk, -FREQ_EXP * dk) for sk, dk in zip(s, d)]

    H = len(units)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (fi, sk, w) in enumerate(units):
        W1[h, fi] = 1.0
        b1[h] = -sk
        W2[rep, h] = w

    # ---- linear prior (in log-chi2 units per SD) ----
    # Only the sample-size ratio is kept. log_effective_n_ratio is read as
    # log(N_target / N_disc): a relatively larger target means more power.
    # Speculative LD / locus-density priors and log10_n_target were left out:
    # dev ablations showed they hurt, likely because they act as trait proxies.
    W0 = np.zeros((2, nf))
    lin = {"log_effective_n_ratio": 0.25}
    for k, v in lin.items():
        if k in idx:
            W0[rep, idx[k]] = v

    b = np.zeros(2)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
