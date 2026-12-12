import numpy as np

# ---------------------------------------------------------------------------
# Hand-set knobs (no fitting).
# ---------------------------------------------------------------------------
W_SRC_R2 = 1.6       # stronger European LD -> more likely to survive
W_DIST = -0.6         # African LD decays over shorter distances
W_SHIFT = 0.0      # big frequency moves -> different haplotype background
W_TS = -0.05          # transitions (CpG) slightly more recurrent
W_MAF_T_LIN = 0.0     # extra linear credit for African MAF (on top of log h)
# Source-side D' proxy: at fixed European r^2, a larger European MAF mismatch
# means r^2 is capped by frequencies (D'~1, no recombinant haplotypes) rather
# than lowered by recombination -> intact haplotype, more likely to transfer.
W_SRC_DPRIME = 3.0    # per std of |maf_source_index - maf_source_tag|

# Frequency-compatibility bound in the target population.
# For two variants with MAFs p<q, max r^2 = p(1-q)/(q(1-p)), i.e.
# log r2max = logit(p) - logit(q) ~= -(q-p) / (m(1-m)).
# Score  -W_LOGR * [ log(d + EPS) - log h(m) ]  - W_DLIN * d_std
W_LOGR = 2.0
W_DLIN = 4.0
EPS = 0.005           # raw-frequency floor (a couple of haplotypes)
MU_MAF = 0.275        # assumed raw mean of African MAF (common: 0.05..0.5)
SD_MAF = 0.13         # assumed raw SD of African MAF

BIAS = 10.0

D_KNOTS =[0.0, 0.03, 0.07, 0.12, 0.2, 0.32, 0.5, 0.8, 1.2, 1.8, 2.6]   # |x8-x9| std
M_KNOTS = [-1.9, -1.6, -1.3, -1.0, -0.6, -0.2, 0.3, 0.9, 1.5]           # x8 / x9 std


def _pwl(f, knots):
    """Piecewise-linear interpolation of f through knots:
    returns value at first knot, slope of first segment, and slope changes."""
    v = np.array([f(t) for t in knots])
    s = np.diff(v) / np.diff(knots)
    return v[0], s[0], np.diff(s)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    pos = classes.index("ld_retained")
    i_a, i_b = idx["maf_target_index"], idx["maf_target_tag"]

    w = np.zeros(n)
    w[idx["source_r2"]] = W_SRC_R2
    w[idx["log1p_distance_bp"]] = W_DIST
    w[idx["abs_af_shift_index"]] = W_SHIFT
    w[idx["abs_af_shift_tag"]] = W_SHIFT
    w[idx["is_transition_index"]] = W_TS
    w[idx["is_transition_tag"]] = W_TS
    w[i_a] += W_MAF_T_LIN
    w[i_b] += W_MAF_T_LIN

    W1, b1, W2r = [], [], []

    # 1) penalty phi(|x|), x = maf_a - maf_b (std units)
    def phi(dstd):
        d = SD_MAF * dstd
        return -W_LOGR * np.log(d + EPS) - W_DLIN * dstd

    _, s0, ds = _pwl(phi, D_KNOTS)
    slopes = [s0] + list(ds)          # slope change at each knot (first = initial slope at 0)
    for t, c in zip(D_KNOTS[:-1], slopes):
        for sg in (1.0, -1.0):
            r = np.zeros(n)
            r[i_a] = sg
            r[i_b] = -sg
            W1.append(r)
            b1.append(-t)
            W2r.append(c)

    # 2) credit +0.5*W_LOGR*log h(m) for each variant's African MAF
    def psi(mstd):
        m = np.clip(MU_MAF + SD_MAF * mstd, 0.02, 0.5)
        return 0.5 * W_LOGR * np.log(m * (1 - m))

    _, s0m, dsm = _pwl(psi, M_KNOTS)
    # linear part: slope of first segment everywhere; hinges change it
    w[i_a] += s0m
    w[i_b] += s0m
    for t, c in zip(M_KNOTS[1:-1], dsm):
        for ii in (i_a, i_b):
            r = np.zeros(n)
            r[ii] = 1.0
            W1.append(r)
            b1.append(-t)
            W2r.append(c)

    # 3) source D' proxy: + W_SRC_DPRIME * |maf_source_index - maf_source_tag|
    if W_SRC_DPRIME != 0.0:
        for sg in (1.0, -1.0):
            r = np.zeros(n)
            r[idx["maf_source_index"]] = sg
            r[idx["maf_source_tag"]] = -sg
            W1.append(r)
            b1.append(0.0)
            W2r.append(W_SRC_DPRIME)

    W1 = np.array(W1)
    b1 = np.array(b1)
    H = W1.shape[0]
    W2 = np.zeros((2, H))
    W2[pos] = np.array(W2r)

    W0 = np.zeros((2, n))
    W0[pos] = w
    b = np.zeros(2)
    # Constant offset only (ranking unaffected): puts the 0/1 boundary near
    # d/(m(1-m)) ~ 0.15, i.e. African r2max ~ 0.85.
    b[pos] = BIAS
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
