"""Hand-set scoring model for strong chromatin insulation boundaries.

score = logit[1] - logit[0].  All weight is put on logit[1]; logit[0] is zero.

The score is a sum of saturating (concave, piecewise-linear) functions of the
local CTCF / RAD21 occupancy, built from ReLU hinges:

    hinge(v, t) = relu(v - t)
    concave(u)  = u - 0.5*relu(u-1) - 0.25*relu(u-3)  (slope 1, then 0.5, then 0.25)
    indicator   = relu(d/d1) - relu(d/d1 - 1) = min(d/d1, 1)  (>= one peak in window)

Biology encoded:
  * Strong boundaries are almost always occupied by CTCF *and* cohesin (RAD21)
    within a few kb; the strength of insulation grows with the number / strength
    of the CTCF sites (clusters of convergent-capable sites), but saturates.
  * Co-occupancy (CTCF peak + RAD21 peak locally) is more informative than either
    alone -> an AND-like hinge on the two local peak densities.
  * A motif in the local window supports a genuine, sequence-encoded CTCF site.
  * The 100 kb context is a *penalty*: a strong, prominent insulation minimum needs
    the occupancy to be concentrated at the bin rather than spread over a region
    full of CTCF/cohesin sites (where many small minima share the insulation and
    none is prominent).  Score ~ local strength minus a fraction of regional load.
"""
import numpy as np

# Scale constants (raw units).  One peak in a 25 kb-radius window (50 kb) is a
# density of 0.02 /kb; one peak in a 100 kb-radius window (200 kb) is 0.005 /kb.
D1_25 = 0.02
D1_100 = 0.005
CTCF_PEAK = 150.0      # typical strong single CTCF peak signal
RAD21_PEAK = 80.0      # typical strong single RAD21 peak signal

P = dict(
    w_c25=1.0,      # concave(ctcf_signal_sum_25kb / CTCF_PEAK)
    w_r25=1.0,      # concave(rad21_signal_sum_25kb / RAD21_PEAK)
    w_cn25=0.7,     # indicator of >=1 CTCF peak locally
    w_rn25=0.7,     # indicator of >=1 RAD21 peak locally
    w_and=0.8,    # CTCF AND RAD21 local peaks
    w_m25=0.3,    # local motif density (capped)
    w_c100=-0.7,    # regional CTCF signal (concave, per 4 peaks)
    w_r100=-0.7,    # regional RAD21 signal
    w_cn100=0.0,    # regional CTCF peak count (tested -0.3: slightly worse)
    w_rn100=0.0,    # regional RAD21 peak count
)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    pos = classes.index("strong_boundary")

    rows, biases, outw = [], [], []
    lin = np.zeros(nf)

    def unit(vec, bias, w):
        rows.append(vec)
        biases.append(bias)
        outw.append(w)

    def e(name, scale):
        v = np.zeros(nf)
        v[idx[name]] = 1.0 / scale
        return v

    def concave(name, scale, w):
        # w * (u - 0.5 relu(u-1) - 0.25 relu(u-3)), u = x/scale >= 0
        lin[idx[name]] += w / scale
        unit(e(name, scale), -1.0, -0.5 * w)
        unit(e(name, scale), -3.0, -0.25 * w)

    def indicator(name, d1, w):
        # w * min(x/d1, 1)
        lin[idx[name]] += w / d1
        unit(e(name, d1), -1.0, -w)

    concave("ctcf_signal_sum_25kb", CTCF_PEAK, P["w_c25"])
    concave("rad21_signal_sum_25kb", RAD21_PEAK, P["w_r25"])
    indicator("ctcf_peak_density_25kb", D1_25, P["w_cn25"])
    indicator("rad21_peak_density_25kb", D1_25, P["w_rn25"])

    # AND: relu(nc + nr - 1) - relu(nc + nr - 2), nc,nr = peak counts in 50 kb
    v = np.zeros(nf)
    v[idx["ctcf_peak_density_25kb"]] = 1.0 / D1_25
    v[idx["rad21_peak_density_25kb"]] = 1.0 / D1_25
    unit(v.copy(), -1.0, P["w_and"])
    unit(v.copy(), -2.0, -P["w_and"])

    # local motif: min(count, 2) * w/2
    lin[idx["ctcf_motif_density_25kb"]] += 0.5 * P["w_m25"] / D1_25
    unit(e("ctcf_motif_density_25kb", D1_25), -2.0, -0.5 * P["w_m25"])

    concave("ctcf_signal_sum_100kb", 4 * CTCF_PEAK, P["w_c100"])
    concave("rad21_signal_sum_100kb", 4 * RAD21_PEAK, P["w_r100"])
    if P.get("w_cn100"):
        concave("ctcf_peak_density_100kb", 4 * D1_100, P["w_cn100"])
    if P.get("w_rn100"):
        concave("rad21_peak_density_100kb", 4 * D1_100, P["w_rn100"])

    H = len(rows)
    W1 = np.array(rows)
    b1 = np.array(biases)
    W2 = np.zeros((2, H))
    W2[pos] = np.array(outw)
    W0 = np.zeros((2, nf))
    W0[pos] = lin
    b = np.zeros(2)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
