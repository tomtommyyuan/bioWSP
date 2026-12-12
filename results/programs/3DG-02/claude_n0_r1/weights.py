import numpy as np

# Hand-set model for "strong insulation boundary" vs "clearly not a boundary".
# All weights are written by hand from prior knowledge; nothing is fitted.
#
# score = logits[1] - logits[0]; logits[0] is held at 0, so every term below
# adds to the boundary logit.  The hidden layer is used only to build
# monotone, saturating (concave) functions and step/AND functions of the raw
# inputs, so that heavy-tailed signal sums cannot dominate the ranking and so
# that "any CTCF / cohesin peak nearby" counts a lot more than "one more peak".


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cls = {c: i for i, c in enumerate(classes)}
    pos = cls["strong_boundary"]
    n_in = len(features)

    units = []  # list of (input-weight dict, bias, output weight)

    def unit(win, bias, wout):
        units.append((win, bias, wout))

    def concave(win, knots_slopes, start_bias=0.0):
        """Piecewise-linear monotone function of the linear form `win`.
        knots_slopes: list of (knot, slope_change); first knot is usually 0."""
        for knot, dslope in knots_slopes:
            unit(win, start_bias - knot, dslope)

    # Unit scales (raw units -> "natural" units)
    # A 25 kb-radius window spans ~50 kb, so one peak there is a density of
    # ~0.02 /kb; a 100 kb-radius window spans ~200 kb, so one peak ~0.005 /kb.
    # Typical single-peak signal: CTCF ~150, RAD21 ~90 (from medians/99th pct).
    C25D, C25S = idx["ctcf_peak_density_25kb"], idx["ctcf_signal_sum_25kb"]
    C1D, C1S = idx["ctcf_peak_density_100kb"], idx["ctcf_signal_sum_100kb"]
    R25D, R25S = idx["rad21_peak_density_25kb"], idx["rad21_signal_sum_25kb"]
    R1D, R1S = idx["rad21_peak_density_100kb"], idx["rad21_signal_sum_100kb"]
    M25, M1 = idx["ctcf_motif_density_25kb"], idx["ctcf_motif_density_100kb"]

    # --- 1. Presence of at least one local peak (step at ~1 peak in +-25 kb)
    step = 0.015  # density reached with a single peak in a ~50-55 kb window
    for d, w in ((C25D, 1.0), (R25D, 1.2)):
        unit({d: 1.0 / step}, 0.0, w)
        unit({d: 1.0 / step}, -1.0, -w)

    # --- 2. Co-occupancy: CTCF *and* cohesin peaks both nearby (AND of steps)
    # relu(nc + nr - 1) - relu(nc + nr - 2) with nc, nr in "peaks" ~ 1 when
    # each factor has one peak; only reaches 1 when both are present.
    unit({C25D: 1.0 / 0.02, R25D: 1.0 / 0.02}, -1.0, 1.0)
    unit({C25D: 1.0 / 0.02, R25D: 1.0 / 0.02}, -2.0, -1.0)

    # --- 3. Local signal strength, concave (strong sites insulate more, but
    # with diminishing returns).  cs = CTCF sum / 300 (~2 typical peaks),
    # rs = RAD21 sum / 180.
    cs = {C25S: 1.0 / 300.0}
    rs = {R25S: 1.0 / 180.0}
    concave(cs, [(0.0, 1.0), (1.0, -0.5), (3.0, -0.4)])
    concave(rs, [(0.0, 1.2), (1.0, -0.6), (3.0, -0.5)])
    # joint strong CTCF+cohesin signal (loop-anchor-like), capped
    both = {C25S: 1.0 / 300.0, R25S: 1.0 / 180.0}
    concave(both, [(1.5, 0.5), (5.0, -0.5)])

    # --- 4. Clusters of local peaks (several CTCF sites = stronger barrier)
    for d, w in ((C25D, 0.15), (R25D, 0.15)):
        npk = {d: 1.0 / 0.02}
        concave(npk, [(1.0, w), (5.0, -w)])

    # --- 5. Broad context (+-100 kb): CTCF/cohesin-rich, domain-dense
    # neighbourhoods carry most strong boundaries; "not a boundary" bins are
    # enriched in sparse, featureless regions.  Small, capped contribution.
    concave({C1S: 1.0 / 1000.0}, [(0.0, 0.35), (2.0, -0.35)])
    concave({R1S: 1.0 / 500.0}, [(0.0, 0.35), (2.0, -0.35)])
    concave({C1D: 1.0 / 0.005}, [(0.0, 0.04), (8.0, -0.04)])
    concave({R1D: 1.0 / 0.005}, [(0.0, 0.04), (8.0, -0.04)])

    # --- 6. CTCF sequence motif density: weak, independent support
    concave({M25: 1.0 / 0.02}, [(0.0, 0.12), (4.0, -0.12)])
    concave({M1: 1.0 / 0.005}, [(0.0, 0.01), (10.0, -0.01)])

    H = len(units)
    assert 1 <= H <= 64, H
    W1 = np.zeros((H, n_in))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (win, bias, wout) in enumerate(units):
        for j, v in win.items():
            W1[h, j] = v
        b1[h] = bias
        W2[pos, h] = wout

    W0 = np.zeros((2, n_in))
    b = np.zeros(2)
    b[pos] = -3.0  # only shifts the score; ranking unaffected
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
