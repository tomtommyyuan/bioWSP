"""Hand-set power model for EUR -> SAS replication of GWAS leads.

Score = estimated log of the expected South Asian non-centrality parameter (NCP):

    NCP_target ~ |z_disc_shrunk| * sqrt(N_target / N_disc) * sqrt(H_target / H_disc),
    H = 2 * maf * (1 - maf)

so  log NCP = log(|z| - c) + 0.5 log H_target - 0.4 log H_disc + (sample-size terms)
              + small transferability corrections.

Each 1-D log term is a piecewise-linear function of one standardized input, built
from ReLU hinges (hidden layer). The raw scale of each input is recovered from
assumed (hand-derived, not fitted) mean/sd values consistent with the percentile
table in TASK.md.
"""
import numpy as np

# Assumed raw-scale of standardized inputs: raw = MU + SD * x
# abs_z: 1st pct (-0.69) ~ 5.45 (GWS threshold), 99th pct (+4.0) ~ 30 -> sd ~5.5, mean ~9.2
Z_MU, Z_SD = 9.2, 5.5
# maf: 1st pct ~0, 99th pct ~0.5
MAFT_MU, MAFT_SD = 0.180, 0.160
MAFD_MU, MAFD_SD = 0.185, 0.157


def _hinges(knots, values, mu, sd, flat_right):
    """Piecewise-linear f(raw) through (knots, values); flat left of knots[0].
    Returns (const, list of (threshold_in_x, weight_in_x_units))."""
    knots = np.asarray(knots, float)
    values = np.asarray(values, float)
    slopes = np.diff(values) / np.diff(knots)
    if flat_right:
        slopes = np.append(slopes, 0.0)
    else:
        slopes = np.append(slopes, slopes[-1])
    units = []
    prev = 0.0
    for k, s in zip(knots, slopes):
        coef = s - prev  # change of slope at knot k (raw units)
        prev = s
        if abs(coef) < 1e-12:
            continue
        # relu(raw - k) = sd * relu(x - (k - mu)/sd)
        units.append(((k - mu) / sd, coef * sd))
    return values[0], units


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    rep = classes.index("replicated")

    rows_W1, rows_b1, w2 = [], [], []
    const = 0.0

    def add_fn(feat, knots, values, mu, sd, flat_right):
        nonlocal const
        c0, units = _hinges(knots, values, mu, sd, flat_right)
        const += c0
        for thr, w in units:
            r = np.zeros(nf)
            r[idx[feat]] = 1.0
            rows_W1.append(r)
            rows_b1.append(-thr)
            w2.append(w)

    # 1) log of winner's-curse-shrunk discovery |z|: log(|z| - 2)
    zk = np.array([5.45, 6.5, 8, 10, 13, 17, 23, 32, 45, 65, 100, 160])
    add_fn("abs_z_discovery", zk, np.log(zk - 2.0), Z_MU, Z_SD, flat_right=False)

    # 2) +0.5 log heterozygosity in target (power in South Asians)
    mk = np.array([0.001, 0.003, 0.007, 0.015, 0.03, 0.06, 0.12, 0.22, 0.35, 0.5])
    het = np.log(2 * mk * (1 - mk))
    add_fn("maf_target_marginal", mk, 0.5 * het, MAFT_MU, MAFT_SD, flat_right=True)

    # 3) -0.4 log heterozygosity in discovery (|beta| = z / sqrt(H_d N_d)),
    #    slightly tempered (rare-variant betas are noisier / more inflated)
    add_fn("maf_discovery", mk, -0.4 * het, MAFD_MU, MAFD_SD, flat_right=True)

    W1 = np.array(rows_W1)
    b1 = np.array(rows_b1)
    H = W1.shape[0]
    W2 = np.zeros((2, H))
    W2[rep] = np.array(w2)

    # Linear terms (log-NCP units per standardized unit)
    W0 = np.zeros((2, nf))
    lin = {
        "log10_n_target": 0.15,          # larger SAS sample -> more power
        "log_effective_n_ratio": -0.10,  # assumed disc/target ratio: larger -> less SAS power
        "abs_af_difference": -0.10,      # frequency/LD divergence -> poorer transfer
        "ld_tag_count_r2_80": 0.03,      # well-tagged haplotype: robust to LD differences
        "ld_score_sum_r2": 0.0,
        "n_significant_within_1mb": 0.0,
        "log1p_distance_nearest_lead": 0.0,
        "is_transition": 0.0,
    }
    for f, w in lin.items():
        W0[rep, idx[f]] = w

    b = np.zeros(2)
    b[rep] = const
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
