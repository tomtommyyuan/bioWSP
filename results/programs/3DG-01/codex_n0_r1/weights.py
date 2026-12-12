"""Hand-specified CTCF loop-ranking model; no training or data access."""

import numpy as np


def build(features, classes):
    """Return an additive, piecewise-linear model in the supplied column order."""
    idx = {name: i for i, name in enumerate(features)}
    cls = {name: i for i, name in enumerate(classes)}
    if len(idx) != len(features) or len(cls) != len(classes):
        raise ValueError("Feature and class names must be unique")
    if set(cls) != {"not_called", "called_loop"}:
        raise ValueError("Expected not_called and called_loop classes")

    linear = np.zeros(len(features), dtype=np.float64)
    # Approximate log odds of the stated natural prevalence. This is only an
    # intercept convention; no probability calibration is claimed.
    bias = -6.4
    rows, offsets, coefficients = [], [], []

    def hinge(terms, offset, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        offsets.append(offset)
        coefficients.append(coefficient)

    # Distance prior, zero at log10(distance)=5.3. Slopes in log10 bp are
    # +2.0 below 4.8, -2.3 to 5.5, -3.3 to 6.0, and -4.5 thereafter.
    # The short-distance turn accounts qualitatively for loop-call resolution.
    distance = "log10_distance_bp"
    linear[idx[distance]] = 2.0
    bias += 1.15 - 2.0 * 4.8
    hinge({distance: 1.0}, -4.8, -4.3)
    hinge({distance: 1.0}, -5.5, -1.0)
    hinge({distance: 1.0}, -6.0, -1.2)

    # Both anchors matter, with an extra contribution from the weaker anchor.
    # Evidence saturates: occupancy is not an unbounded residence-time assay.
    for name, slope, center in (
        ("occupancy_left", 0.6, 4.8),
        ("occupancy_right", 0.6, 4.8),
        ("occupancy_min", 0.9, 4.3),
    ):
        linear[idx[name]] += slope
        bias -= slope * center
        hinge({name: 1.0}, -5.5, -slope * (2.0 / 3.0))
        hinge({name: 1.0}, -6.2, -slope / 3.0)

    # Sequence evidence is weaker than ChIP occupancy. Reward the portion
    # between 10 and 20 bits; a thresholded-out motif is not a measured 0-bit
    # binding energy. Center these contributions at 14 bits.
    for name, slope in (
        ("motif_bits_left", 0.04),
        ("motif_bits_right", 0.04),
        ("motif_bits_min", 0.06),
    ):
        hinge({name: 1.0}, -10.0, slope)
        hinge({name: 1.0}, -20.0, -slope)
        bias -= 4.0 * slope

    left = "motif_orientation_left"
    right = "motif_orientation_right"
    absent_left = "motif_absent_left"
    absent_right = "motif_absent_right"
    tied_left = "motif_orientation_tied_left"
    tied_right = "motif_orientation_tied_right"

    # A trustworthy convergent pair receives a cooperative arrest bonus.
    # Missing and strand-tied matches cannot establish convergence.
    hinge(
        {
            "convergent_orientation": 1.0,
            absent_left: -1.0,
            absent_right: -1.0,
            tied_left: -1.0,
            tied_right: -1.0,
        },
        0.0,
        2.6,
    )

    # Each reliable inward-facing motif adds 0.3; an outward-facing motif
    # subtracts 0.3. Thus known convergent/tandem/divergent scores are
    # +3.2 / 0 / -0.6. Gate out arbitrary strand choices for tied matches.
    for strand, absent, tied, inward_sign in (
        (left, absent_left, tied_left, 1.0),
        (right, absent_right, tied_right, -1.0),
    ):
        hinge({strand: inward_sign, absent: -2.0, tied: -2.0}, 0.0, 0.3)
        hinge({strand: -inward_sign, absent: -2.0, tied: -2.0}, 0.0, -0.3)

    # An inward-facing known anchor plus an unknown partner still leaves
    # convergence possible. Give partial credit, below confirmed convergence.
    # The flags are mutually exclusive for actual peaks; cross-gating also
    # avoids double rewards if an inconsistent input sets both flags.
    for strand, inward_sign, own_absent, own_tied, other_absent, other_tied in (
        (left, 1.0, absent_left, tied_left, absent_right, tied_right),
        (right, -1.0, absent_right, tied_right, absent_left, tied_left),
    ):
        for unknown, alternate in (
            (other_absent, other_tied),
            (other_tied, other_absent),
        ):
            hinge(
                {
                    strand: inward_sign,
                    unknown: 1.0,
                    alternate: -1.0,
                    own_absent: -1.0,
                    own_tied: -1.0,
                },
                -1.0,
                0.6,
            )

    # Modest extra uncertainty for a motif that did not pass the scan cutoff.
    linear[idx[absent_left]] = -0.25
    linear[idx[absent_right]] = -0.25

    hidden = len(rows)
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W2 = np.zeros((len(classes), hidden), dtype=np.float64)
    called = cls["called_loop"]
    W0[called] = linear
    b[called] = bias
    W2[called] = coefficients
    return {
        "W0": W0,
        "b": b,
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": W2,
    }
