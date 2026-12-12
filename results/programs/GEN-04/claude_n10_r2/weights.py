import numpy as np

# Power-transfer model, hand-written.
#
# For a quantitative trait the expected association Z of a variant is
#     E|Z| ~ |beta| * sqrt(2 p (1-p) N) / sigma.
# If the same per-allele effect carries over to the South Asian sample, the expected target Z is
#     z_t ~ |z_d| * sqrt(H_t / H_d) * sqrt(N_t / N_d) * rho,      H = 2p(1-p)
# and a lead replicates when z_t clears a Bonferroni-sized threshold (|Z| ~ 4.5-5). Ranking by
# P(replicate) = Phi(z_t - c) is the same as ranking by log z_t, which is additive:
#     log z_t = log|z_d| + 0.5 log H_t - 0.5 log H_d + 0.5 log(N_t/N_d) + log rho.
# The logs are built with ReLU units as piecewise-linear interpolations on raw scales recovered
# (approximately) from the standardized percentiles quoted in TASK.md.

# Approximate raw = mean + sd * standardized, inferred from the quoted percentiles.
ABSZ_MEAN, ABSZ_SD = 8.5, 4.4        # 1st pct z~5.45 (genome-wide threshold), 99th ~26
MAFT_MEAN, MAFT_SD = 0.18, 0.16      # -1.13 -> 0.0, +2.00 -> 0.5
MAFD_MEAN, MAFD_SD = 0.185, 0.157    # -1.18 -> 0.0, +2.01 -> 0.5
Z_ONLY = False  # ablation switch: rank by discovery |Z| alone
USE_HD = False  # ablation switch: include -0.5 log H_discovery


def _pwl(raw_mean, raw_sd, func, knots):
    """Piecewise-linear interpolation of func on raw = raw_mean + raw_sd * x.

    Returns (w_lin, b_lin, units) where the model contribution is
        w_lin * x + b_lin + sum_k c_k * relu(a_k * x + d_k)
    and units is a list of (a_k, d_k, c_k).
    """
    knots = np.asarray(knots, float)
    vals = np.array([func(k) for k in knots])
    slopes = np.diff(vals) / np.diff(knots)          # slope in raw units on each segment
    # linear part: vals[0] + slopes[0] * (raw - knots[0])
    w_lin = slopes[0] * raw_sd
    b_lin = vals[0] + slopes[0] * (raw_mean - knots[0])
    units = []
    for i in range(1, len(slopes)):
        c = slopes[i] - slopes[i - 1]
        # relu(raw - knot_i) = relu(raw_sd * x + raw_mean - knot_i)
        units.append((raw_sd, raw_mean - knots[i], c))
    # beyond last knot keep last slope (log z keeps growing slowly; maf capped at 0.5 anyway)
    return w_lin, b_lin, units


def _logH(p):
    p = min(max(p, 1e-4), 0.5)
    return np.log(2 * p * (1 - p))


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    F = len(features)
    w0 = np.zeros(F)
    b0 = 0.0
    hidden = []   # (input index, a, d, c) -> c * relu(a * x[idx] + d)

    def add(feat, scale, pwl):
        nonlocal b0
        w_lin, b_lin, units = pwl
        w0[idx[feat]] += scale * w_lin
        b0 += scale * b_lin
        for a, d, c in units:
            hidden.append((idx[feat], a, d, scale * c))

    # log |z_discovery|
    add('abs_z_discovery', 1.0,
        _pwl(ABSZ_MEAN, ABSZ_SD, lambda z: np.log(max(z, 1.0)),
             [4.0, 6.0, 8.0, 11.0, 15.0, 20.0, 27.0, 36.0, 48.0, 65.0, 90.0]))

    if Z_ONLY:
        return _pack(w0, b0, hidden, F)

    # +0.5 log H_target  (low South Asian frequency kills power)
    maf_knots = [0.003, 0.01, 0.02, 0.04, 0.07, 0.12, 0.2, 0.3, 0.5]
    add('maf_target_marginal', 0.5, _pwl(MAFT_MEAN, MAFT_SD, _logH, maf_knots))
    # -0.5 log H_discovery  (a rare-in-Europe variant reached its Z with a big effect)
    if USE_HD:
        add('maf_discovery', -0.5, _pwl(MAFD_MEAN, MAFD_SD, _logH, maf_knots))

    # sample size of the target study: more people, more power
    w0[idx['log10_n_target']] += 0.10
    # effective-N ratio: right-skewed, mirrors the left tail of log10_n_target, so read it as
    # discovery/target -> larger means relatively smaller target -> less power
    w0[idx['log_effective_n_ratio']] += -0.05

    # effect transfer (rho): strongly differentiated variants more often sit in loci where
    # LD with the causal variant differs between ancestries -> mild attenuation
    w0[idx['abs_af_difference']] += -0.05

    return _pack(w0, b0, hidden, F)


def _pack(w0, b0, hidden, F):
    H = len(hidden)
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for k, (j, a, d, c) in enumerate(hidden):
        W1[k, j] = a
        b1[k] = d
        W2[1, k] = c / 2.0
        W2[0, k] = -c / 2.0

    W0 = np.stack([-w0 / 2.0, w0 / 2.0])
    b = np.array([-b0 / 2.0, b0 / 2.0])
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
