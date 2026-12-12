"""Hand-set scorer for strong insulation boundaries (no training).

score = logits[1] - logits[0]; logits[0] is held at 0, so the whole score lives in logits[1].
The score is an additive "evidence" sum of concave (log-like, saturating) piecewise-linear
transforms of the local CTCF / RAD21 occupancy, built from ReLU hinges, plus a CTCF-RAD21
co-occupancy term (min of the two local peak counts) and small contributions from the
broad 100 kb context and the CTCF sequence motif.
"""
import numpy as np


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n_in = len(features)
    pos = classes.index("strong_boundary")

    w_lin = np.zeros(n_in)      # direct linear part of the score
    hidden_w, hidden_b, hidden_out = [], [], []

    def unit(scale_vec_items):
        v = np.zeros(n_in)
        for name, coef in scale_vec_items:
            v[idx[name]] += coef
        return v

    def add_hinge(vec, thr, out):
        """adds out * relu(vec @ x - thr)"""
        hidden_w.append(vec.copy())
        hidden_b.append(-float(thr))
        hidden_out.append(float(out))

    def concave(name, unit_size, weight, knots=((1.0, 0.5), (3.0, 0.25), (6.0, 0.15))):
        """weight * f(x/unit_size), f has slope 1 until 1, then 0.5, 0.25, 0.1 (log-like)."""
        u = unit([(name, 1.0 / unit_size)])
        w_lin[:] += weight * u
        for thr, drop in knots:
            add_hinge(u, thr, -weight * drop)

    def capped(name, unit_size, weight, cap=1.0):
        """weight * min(x/unit_size, cap): a soft 'is any peak present' indicator."""
        u = unit([(name, 1.0 / unit_size)])
        w_lin[:] += weight * u
        add_hinge(u, cap, -weight)

    # One peak in a 25 kb-radius window gives a density of ~0.02 per kb; in a 100 kb-radius
    # window ~0.005 per kb. A typical CTCF peak carries ~150 signal units, RAD21 ~90
    # (from the medians: ~2 peaks and ~300 / ~180 signal per 100 kb-radius window).
    PEAK25, PEAK100 = 0.02, 0.005
    C_SIG, R_SIG = 150.0, 90.0

    # --- local presence: strong boundaries almost always carry a CTCF+cohesin site within 25 kb
    capped("ctcf_peak_density_25kb", PEAK25, 1.0)
    capped("rad21_peak_density_25kb", PEAK25, 1.2)

    # --- local strength: the strongest insulators are the strongest (cohesin-retaining) CTCF sites
    concave("ctcf_signal_sum_25kb", C_SIG, 0.8)
    concave("rad21_signal_sum_25kb", R_SIG, 1.0)

    # --- clustering of sites (multiple CTCF sites, often divergent pairs) beyond the first peak
    concave("ctcf_peak_density_25kb", PEAK25, 0.3)

    # --- co-occupancy: min(CTCF count, RAD21 count) = Cd - relu(Cd - Rd)
    cd = unit([("ctcf_peak_density_25kb", 1.0 / PEAK25)])
    rd = unit([("rad21_peak_density_25kb", 1.0 / PEAK25)])
    w_co = 0.5
    w_lin[:] += w_co * cd
    add_hinge(cd - rd, 0.0, -w_co)

    # --- broad context: boundaries sit in CTCF/cohesin-rich, gene-dense neighbourhoods
    concave("ctcf_signal_sum_100kb", 4 * C_SIG, 0.25)
    concave("rad21_signal_sum_100kb", 4 * R_SIG, 0.25)
    concave("ctcf_peak_density_100kb", 4 * PEAK100, 0.1)
    concave("rad21_peak_density_100kb", 4 * PEAK100, 0.1)

    # --- sequence motif: a weaker, occupancy-independent hint of a CTCF site
    capped("ctcf_motif_density_25kb", PEAK25, 0.3)
    concave("ctcf_motif_density_25kb", PEAK25, 0.1)
    concave("ctcf_motif_density_100kb", 4 * PEAK100, 0.05)

    H = len(hidden_w)
    W0 = np.zeros((2, n_in))
    W0[pos] = w_lin
    b = np.zeros(2)
    W1 = np.array(hidden_w)
    b1 = np.array(hidden_b)
    W2 = np.zeros((2, H))
    W2[pos] = np.array(hidden_out)
    assert 1 <= H <= 64, H
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
