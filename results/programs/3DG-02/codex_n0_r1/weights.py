import numpy as np


def build(features, classes):
    """Hand-set occupancy heuristic; all scales and coefficients are fixed.

    The score combines local binding, bounded CTCF/RAD21 co-occupancy,
    broad support, and local enrichment. No data are accessed or fitted.
    """
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {"not_a_boundary", "strong_boundary"}:
        raise ValueError("Expected the two boundary classes")

    n = len(features)
    linear = np.zeros(n, dtype=np.float64)
    hidden, offsets, output = [], [], []

    def feature(name, scale):
        vector = np.zeros(n, dtype=np.float64)
        vector[idx[name]] = scale
        return vector

    def hinge(vector, threshold, coefficient):
        hidden.append(vector.copy())
        offsets.append(-float(threshold))
        output.append(float(coefficient))

    def diminishing(vector, knots, slopes):
        # Slopes include the final zero slope: rewards have a hard upper bound.
        linear[:] += slopes[0] * vector
        for i, knot in enumerate(knots):
            hinge(vector, knot, slopes[i + 1] - slopes[i])

    def capped(vector, limit, coefficient):
        # coefficient * min(vector @ x, limit), for nonnegative raw features.
        linear[:] += coefficient * vector
        hinge(vector, limit, -coefficient)

    def joint(left, right, threshold, coefficient):
        # For u,v >= 0, this is a bounded, monotone soft AND:
        # relu(u+v-t) - relu(u-t) - relu(v-t).
        # It vanishes if either input is zero and equals t if both exceed t.
        hinge(left + right, threshold, coefficient)
        hinge(left, threshold, -coefficient)
        hinge(right, threshold, -coefficient)

    # A radius-25-kb window spans 50 kb: density * 50 is a peak count.
    # Signal reference units are hand-chosen, with CTCF roughly twice RAD21
    # on the scales reported in TASK.md. These are not learned parameters.
    c_count = feature("ctcf_peak_density_25kb", 50.0)
    r_count = feature("rad21_peak_density_25kb", 50.0)
    c_signal = feature("ctcf_signal_sum_25kb", 1.0 / 150.0)
    r_signal = feature("rad21_signal_sum_25kb", 1.0 / 75.0)

    # Counts retain information about clusters even when signal saturates.
    diminishing(c_count, (2.0, 5.0, 10.0), (0.70, 0.35, 0.10, 0.0))
    diminishing(r_count, (2.0, 5.0, 10.0), (0.55, 0.30, 0.08, 0.0))
    diminishing(c_signal, (2.0, 5.0, 10.0), (0.45, 0.15, 0.03, 0.0))
    diminishing(r_signal, (2.0, 5.0, 10.0), (0.40, 0.14, 0.03, 0.0))

    # At two peaks plus signals of 300 CTCF / 150 RAD21, evidence equals 1.
    # Occupancy counts carry more weight than assay-specific signal units.
    c_local = 0.325 * c_count + 0.175 * c_signal
    r_local = 0.325 * r_count + 0.175 * r_signal
    for threshold, coefficient in ((0.75, 1.20), (2.0, 0.75), (4.0, 0.25)):
        joint(c_local, r_local, threshold, coefficient)

    # Broad features are expressed per 50 kb, so nested windows are comparable.
    # A radius-100-kb window has four times the span of the local window.
    c_broad_count = feature("ctcf_peak_density_100kb", 50.0)
    r_broad_count = feature("rad21_peak_density_100kb", 50.0)
    c_broad_signal = feature("ctcf_signal_sum_100kb", 1.0 / 600.0)
    r_broad_signal = feature("rad21_signal_sum_100kb", 1.0 / 300.0)
    capped(c_broad_count, 3.0, 0.20)
    capped(r_broad_count, 3.0, 0.15)
    capped(c_broad_signal, 4.0, 0.12)
    capped(r_broad_signal, 4.0, 0.10)

    # Positive local-versus-broad contrast favors focal occupancy. Broad
    # abundance itself remains useful supporting evidence, with limited weight.
    c_broad = 0.325 * c_broad_count + 0.175 * c_broad_signal
    r_broad = 0.325 * r_broad_count + 0.175 * r_broad_signal
    for contrast, coefficient in ((c_local - c_broad, 0.30),
                                  (r_local - r_broad, 0.25)):
        hinge(contrast, 0.0, coefficient)
        hinge(contrast, 1.5, -coefficient)

    # Sequence support is weak and capped; occupancy is the primary evidence.
    capped(feature("ctcf_motif_density_25kb", 50.0), 3.0, 0.10)
    capped(feature("ctcf_motif_density_100kb", 50.0), 2.0, 0.04)

    positive = classes.index("strong_boundary")
    w0 = np.zeros((2, n), dtype=np.float64)
    w2 = np.zeros((2, len(hidden)), dtype=np.float64)
    w0[positive] = linear
    w2[positive] = output
    return {
        "W0": w0,
        "b": np.zeros(2, dtype=np.float64),
        "W1": np.asarray(hidden, dtype=np.float64),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": w2,
    }
