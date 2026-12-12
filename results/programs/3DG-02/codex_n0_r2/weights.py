"""Hand-specified CTCF/cohesin boundary score; no fitting or data access."""

import numpy as np


def build(features, classes):
    """Return a single-hidden-layer ReLU model in the requested axis order."""
    expected = (
        "ctcf_peak_density_25kb",
        "ctcf_signal_sum_25kb",
        "ctcf_peak_density_100kb",
        "ctcf_signal_sum_100kb",
        "rad21_peak_density_25kb",
        "rad21_signal_sum_25kb",
        "rad21_peak_density_100kb",
        "rad21_signal_sum_100kb",
        "ctcf_motif_density_25kb",
        "ctcf_motif_density_100kb",
    )
    if len(features) != len(expected) or set(features) != set(expected):
        raise ValueError("Expected the ten named occupancy and motif features")
    if len(classes) != 2 or set(classes) != {
        "not_a_boundary", "strong_boundary"
    }:
        raise ValueError("Expected the two boundary classes")

    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("strong_boundary")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    hidden_weights = []
    hidden_biases = []
    output_weights = []

    def vector(**coefficients):
        v = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            v[idx[name]] = coefficient
        return v

    def hinge(v, threshold, coefficient):
        hidden_weights.append(v.copy())
        hidden_biases.append(-float(threshold))
        output_weights.append(float(coefficient))

    def diminishing(v, coefficient):
        # g(0)=0. The decreasing, positive slopes retain ranking information
        # in the tail while reducing the influence of extreme peak signals.
        knots = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
        slopes = (1.0, 0.75, 0.50, 0.30, 0.16, 0.08, 0.04)
        w0[positive] += coefficient * slopes[0] * v
        for threshold, before, after in zip(knots, slopes, slopes[1:]):
            hinge(v, threshold, coefficient * (after - before))

    def clipped_bonus(v, start, width, coefficient):
        # coefficient * min(max(v @ x - start, 0), width).
        hinge(v, start, coefficient)
        hinge(v, start + width, -coefficient)

    # Radius 25 kb gives an approximately 50 kb window. Density * 50 is
    # its approximate peak count. Both count and peak strength contribute.
    # Signal scales reflect the raw magnitudes supplied in TASK.md, with
    # RAD21 on about half the CTCF scale; these are fixed, unfitted constants.
    c_local = vector(
        ctcf_peak_density_25kb=25.0, ctcf_signal_sum_25kb=1.0 / 200.0
    )
    r_local = vector(
        rad21_peak_density_25kb=25.0, rad21_signal_sum_25kb=1.0 / 100.0
    )

    # Express the wider window as occupancy per 50 kb as well. Its signal
    # sum spans four times the length; a density already accounts for length.
    c_broad = vector(
        ctcf_peak_density_100kb=25.0, ctcf_signal_sum_100kb=1.0 / 800.0
    )
    r_broad = vector(
        rad21_peak_density_100kb=25.0, rad21_signal_sum_100kb=1.0 / 400.0
    )

    # Nearby bound CTCF and cohesin provide the main architectural evidence.
    # For nonnegative C,R, concavity makes g(C)+g(R)-g(C+R) a nonnegative
    # agreement bonus, zero if either protein has no local evidence.
    agreement = 0.75
    diminishing(c_local, 1.00 + agreement)
    diminishing(r_local, 1.15 + agreement)
    diminishing(c_local + r_local, -agreement)
    diminishing(c_broad, 0.35)
    diminishing(r_broad, 0.40)

    # Several nearby binding sites support a robust extrusion barrier.
    # Reward additional sites after the first, with a cap at four sites.
    clipped_bonus(vector(ctcf_peak_density_25kb=50.0), 1.0, 3.0, 0.25)
    clipped_bonus(vector(rad21_peak_density_25kb=50.0), 1.0, 3.0, 0.25)

    # Modest local concentration bonuses. Subtracting densities compares
    # equal lengths despite the overlap between the two centered windows.
    clipped_bonus(
        vector(ctcf_peak_density_25kb=50.0, ctcf_peak_density_100kb=-50.0),
        0.0, 2.0, 0.20,
    )
    clipped_bonus(
        vector(rad21_peak_density_25kb=50.0, rad21_peak_density_100kb=-50.0),
        0.0, 2.0, 0.20,
    )

    # Sequence matches are weak supporting evidence: they do not establish
    # binding, cohesin arrest, or the convergent orientations of paired sites.
    diminishing(vector(ctcf_motif_density_25kb=50.0), 0.12)
    diminishing(vector(ctcf_motif_density_100kb=50.0), 0.04)

    w1 = np.asarray(hidden_weights, dtype=np.float64)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    w2 = np.zeros((2, len(hidden_weights)), dtype=np.float64)
    w2[positive] = np.asarray(output_weights, dtype=np.float64)
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
