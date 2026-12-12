"""Hand-written CTCF occupancy model; no training or external inputs.

The positive logit is a sum of accessibility splines, bounded chromatin
contrasts, and soft detectors for the conserved CTCF sequence core.
"""

import numpy as np


def build(features, classes):
    """Return deterministic weights in the feature/class order requested."""
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {"not_occupied", "occupied"}:
        raise ValueError("Expected the two CTCF occupancy classes")

    n = len(features)
    positive = classes.index("occupied")
    direct = np.zeros(n, dtype=np.float64)
    hidden_rows = []
    hidden_biases = []
    hidden_outputs = []

    def vector(terms):
        row = np.zeros(n, dtype=np.float64)
        for name, weight in terms.items():
            row[idx[name]] = weight
        return row

    def hinge(row, threshold, output):
        hidden_rows.append(row.copy())
        hidden_biases.append(-float(threshold))
        hidden_outputs.append(float(output))

    def spline(row, knots, values, final_slope):
        # A continuous piecewise-linear curve, starting at (0, 0).
        # Signal inputs are nonnegative by the feature definition.
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        direct[:] += slopes[0] * row
        for j in range(1, len(knots) - 1):
            hinge(row, knots[j], slopes[j] - slopes[j - 1])
        hinge(row, knots[-1], final_slope - slopes[-1])

    # Prefer the surrounding 101 bp: bound CTCF can protect the motif itself
    # from DNase cleavage. The 20 bp measurement remains supporting evidence.
    local = vector({"dnase_100bp": 0.85, "dnase_motif": 0.15})
    spline(
        local,
        (0.0, 0.05, 0.15, 0.40, 0.80, 1.60, 3.20, 6.00),
        (0.0, 0.65, 1.55, 2.80, 3.90, 5.00, 5.90, 6.40),
        final_slope=0.08,
    )

    # A broad accessible neighborhood helps, but is much less specific than
    # accessibility at the candidate. All spline heights are chosen by hand.
    broad = vector({"dnase_1kb": 1.0})
    spline(
        broad,
        (0.0, 0.10, 0.40, 1.00, 2.00, 4.00),
        (0.0, 0.15, 0.45, 0.70, 0.90, 1.05),
        final_slope=0.025,
    )

    direct[idx["dnase_peak"]] += 1.35
    distance = vector({"dnase_peak_distance": 1.0})
    # Little penalty within ~100 bp; a stronger decline out to ~32 kb.
    # Beyond that, distance has no further effect. The supplied feature is
    # already log10(1 + distance), so it must not be logged again.
    direct[:] -= 0.10 * distance
    hinge(distance, 2.0, -0.35)
    hinge(distance, 4.5, 0.45)

    # Small, bounded bonuses for a footprint and a locally concentrated DHS.
    # These are weak proxies: the inputs are averages, not cleavage profiles.
    footprint = vector({"dnase_100bp": 1.0, "dnase_motif": -1.0})
    hinge(footprint, 0.05, 0.60)
    hinge(footprint, 0.65, -0.60)
    focal = vector({"dnase_100bp": 1.0, "dnase_1kb": -1.0})
    hinge(focal, 0.10, 0.30)
    hinge(focal, 1.60, -0.30)

    # Qualitative mismatch costs, in A/C/G/T order, for CCACCAGGGGGCGC.
    # These are manually chosen preferences, NOT the HOCOMOCO PWM or a
    # fitted matrix. In particular, allow G at core position 4, T at 5,
    # A at 8, T at 9, A at 13, and G at 14. The nearly invariant CC, A,
    # and G contacts incur larger costs when broken.
    costs = np.array(
        [
            [2.50, 0.00, 2.50, 2.50],  # C
            [4.00, 0.00, 4.00, 4.00],  # C
            [0.00, 3.00, 2.50, 2.50],  # A
            [2.00, 0.00, 0.50, 3.00],  # C/G
            [1.25, 0.00, 2.00, 0.35],  # C/T
            [0.00, 3.50, 3.00, 3.50],  # A
            [4.50, 4.50, 0.00, 4.50],  # G
            [0.50, 3.50, 0.00, 3.50],  # G/A
            [2.50, 3.50, 0.00, 0.40],  # G/T
            [4.00, 4.00, 0.00, 4.00],  # G
            [2.50, 4.00, 0.00, 2.50],  # G
            [2.00, 0.00, 4.00, 2.50],  # C
            [0.35, 3.50, 0.00, 3.50],  # G/A
            [1.75, 0.00, 0.50, 2.50],  # C/G
        ],
        dtype=np.float64,
    )

    # Fit this 14 bp core anywhere fully within the specified 20 bp match.
    # Testing both orientations avoids assuming how the named motif's PWM
    # is oriented relative to the conventional sequence written above.
    # Each detector adds 0.28 * max(0, 10 - mismatch_cost), at most 2.8
    # on valid one-hot DNA. This is a sum of soft detections, not a max.
    for oriented_costs in (costs, costs[::-1, ::-1]):
        for start in range(-10, -3):
            row = np.zeros(n, dtype=np.float64)
            for j, base_costs in enumerate(oriented_costs):
                for base, cost in zip("ACGT", base_costs):
                    row[idx[f"pos_{start + j}_{base}"]] = -cost
            hinge(row, -10.0, 0.28)

    # The offset sets a plausible decision threshold only. It cannot affect
    # AUROC or AUPRC and is not a calibrated occupancy probability.
    W0 = np.zeros((2, n), dtype=np.float64)
    W0[positive] = direct
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -5.0
    W1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    W2[positive] = hidden_outputs
    assert 1 <= len(hidden_rows) <= 64
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
