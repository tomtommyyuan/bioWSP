"""Hand-written retention-time model for tryptic peptides on C18 / 0.1% formic acid.

Structure (all constants written by hand, see FINAL.md):
  H      = sum_aa Rc[aa] * n_aa                       (additive hydrophobicity, SSRCalc-like units)
         + N-terminal shrinkage of the first residue  (residue next to the charged amine counts less)
         + concave length term (piecewise linear in length via ReLU units)
  RT_lin = a + s * H                                  (linear gradient -> RT linear in H)
  pred   = RT_lin, compressed above ~50 min and kept inside the run window [8, 61] min.

a and s are not fitted: s is set so that the spread of the predictions equals an assumed
correlation (EXPECTED_R) times the stated SD of the target (11.7 min), with the spread of H computed
in closed form from the human-proteome amino-acid composition and an assumed tryptic length
distribution; a is set so that the expected prediction equals the stated target mean (33.9 min).
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

# Retention coefficients (relative %ACN-like units). Based on Krokhin's SSRCalc / Guo et al.
# TFA values, with the basic residues made more hydrophilic for formic acid (weak ion pairing),
# Lys more hydrophilic than Arg, Glu/Asp mostly protonated at pH ~2.7, Trp/Tyr/Pro a bit stronger.
RC0 = {
    "W": 12.5, "F": 10.5, "L": 9.6, "I": 8.4, "M": 5.8, "V": 5.0, "Y": 5.3,
    "C": 0.9,  # carbamidomethyl-Cys
    "A": 0.8, "P": 1.8, "T": 0.2, "E": 0.4, "D": -0.3,
    "Q": -0.8, "S": -0.6, "G": -0.8, "N": -1.2,
    "R": -1.5, "K": -3.5, "H": -3.2,
}
BACKBONE = 0.3  # per-residue offset (backbone contact area) for short peptides
RC = {a: v + BACKBONE for a, v in RC0.items()}

# Concave length dependence: the per-residue gain drops beyond these lengths (H units/residue).
LEN_KNOTS = [(12, -1.3), (20, -0.8)]

# Fraction of its normal contribution that the N-terminal residue loses (SSRCalc: ~0.42).
NTERM_SHRINK = 0.42
NTERM_REF = RC["G"]  # shrink towards a 'no side chain' level

# Human proteome amino-acid frequencies (UniProt human reference proteome, percent).
HUMAN_FREQ = {
    "L": 9.96, "S": 8.33, "E": 7.10, "A": 7.02, "G": 6.57, "P": 6.31, "V": 5.96,
    "K": 5.72, "R": 5.64, "T": 5.36, "Q": 4.77, "D": 4.73, "I": 4.33, "F": 3.65,
    "N": 3.58, "Y": 2.66, "H": 2.63, "C": 2.30, "M": 2.13, "W": 1.22,
}

# Target statistics (from TASK.md) and the correlation expected of an additive composition model.
TARGET_MEAN = 33.9
TARGET_SD = 11.7
EXPECTED_R = 0.90

RT_KNEE = 50.0   # above this, predicted RT is compressed (end of gradient / wash)
KNEE_SLOPE = 0.4
RT_MIN, RT_MAX = 8.0, 61.0


def _length_term(n):
    return sum(d * max(n - k, 0) for k, d in LEN_KNOTS)


def _length_dist():
    """Assumed length distribution: 6 + Gamma(shape 3, scale 2.7), on 7..40."""
    L = np.arange(7, 41)
    z = L - 6.0
    w = z ** 2 * np.exp(-z / 2.7)
    return L, w / w.sum()


def _composition():
    """Residue frequencies for internal positions (K/R mostly cleaved) and the C-terminus."""
    f = {a: HUMAN_FREQ[a] for a in AA}
    internal = dict(f)
    internal["K"] = 0.5
    internal["R"] = 0.5
    tot = sum(internal.values())
    internal = {a: v / tot for a, v in internal.items()}
    cterm = {a: 0.0 for a in AA}
    cterm["K"], cterm["R"] = 0.454, 0.502
    rest = 1.0 - 0.956
    others = {a: f[a] for a in AA if a not in "KR"}
    tot = sum(others.values())
    for a, v in others.items():
        cterm[a] = rest * v / tot
    return internal, cterm


def _h_moments(detail=False):
    """Closed-form mean and SD of H under the composition / length model (multinomial)."""
    internal, cterm = _composition()
    c = np.array([RC[a] for a in AA])
    pi = np.array([internal[a] for a in AA])
    pc = np.array([cterm[a] for a in AA])
    nshr = np.array([-NTERM_SHRINK * (RC[a] - NTERM_REF) for a in AA])
    mi, vi = pi @ c, pi @ c ** 2 - (pi @ c) ** 2
    mc, vc = pc @ c, pc @ c ** 2 - (pc @ c) ** 2
    first = c + nshr  # first residue: its Rc plus its N-terminal shrinkage
    m1, v1 = pi @ first, pi @ first ** 2 - (pi @ first) ** 2
    L, pL = _length_dist()
    means = np.array([m1 + (n - 2) * mi + mc + _length_term(n) for n in L])
    varis = np.array([v1 + (n - 2) * vi + vc for n in L])
    mean = pL @ means
    var = pL @ varis + pL @ (means - mean) ** 2
    if detail:
        return mean, np.sqrt(var), np.sqrt(pL @ (means - mean) ** 2), dict(zip(L, means))
    return mean, np.sqrt(var)


def h_weights(features):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    for a in AA:
        w[idx["n_" + a]] += RC[a]
        w[idx["nterm_" + a]] += -NTERM_SHRINK * (RC[a] - NTERM_REF)
    return w, idx


def build(features, classes):
    w, idx = h_weights(features)
    n = len(features)
    mean_h, sd_h = _h_moments()
    s = EXPECTED_R * TARGET_SD / sd_h
    a = TARGET_MEAN - s * mean_h
    Li = idx["length"]

    units_W, units_b, out = [], [], []

    # Length knots: relu(length - k) with weight s*d.
    for k, d in LEN_KNOTS:
        r = np.zeros(n)
        r[Li] = 1.0
        units_W.append(r)
        units_b.append(-float(k))
        out.append(s * d)

    # Approximate linear RT for the nonlinearity units.
    # High end (long / hydrophobic peptides): every length knot active.
    hi_w = s * w.copy()
    hi_b = a
    for k, d in LEN_KNOTS:
        hi_w[Li] += s * d
        hi_b -= s * d * k
    # Low end (short / hydrophilic peptides): no length knot active.
    lo_w, lo_b = s * w, a

    # Compression above the knee.
    units_W.append(hi_w)
    units_b.append(hi_b - RT_KNEE)
    out.append(-(1.0 - KNEE_SLOPE))
    # Ceiling: after compression, stop at RT_MAX.
    rt_hi = RT_KNEE + (RT_MAX - RT_KNEE) / KNEE_SLOPE
    units_W.append(hi_w)
    units_b.append(hi_b - rt_hi)
    out.append(-KNEE_SLOPE)
    # Floor at RT_MIN.
    units_W.append(-lo_w)
    units_b.append(RT_MIN - lo_b)
    out.append(1.0)

    return {
        "W0": (s * w)[None, :],
        "b": np.array([a]),
        "W1": np.array(units_W),
        "b1": np.array(units_b),
        "W2": np.array(out)[None, :],
    }
