"""Deterministic, hand-written cross-ancestry replication ranking model.

Scores approximate log target noncentrality. Raw-scale conversions are
assumptions, not recovered normalization statistics or fitted parameters.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("replicated")
    w0 = np.zeros((len(classes), len(features)), dtype=float)
    bias = np.zeros(len(classes), dtype=float)
    hidden, offsets, outputs = [], [], []

    def linear(name, coefficient):
        w0[positive, idx[name]] += coefficient

    def hinge(name, knot, coefficient):
        row = np.zeros(len(features), dtype=float)
        row[idx[name]] = 1.0
        hidden.append(row)
        offsets.append(-knot)
        outputs.append(coefficient)

    def piecewise(name, knots, values, scale=1.0):
        """Linear interpolation, with flat extrapolation outside the knots."""
        slopes = np.diff(values) / np.diff(knots)
        bias[positive] += scale * values[0]
        previous = 0.0
        for knot, slope in zip(knots[:-1], slopes):
            hinge(name, knot, scale * (slope - previous))
            previous = slope
        hinge(name, knots[-1], -scale * previous)

    # z = 5.45 + 2 * (standardized |z| + 0.75) is a rough,
    # explicitly assumed discovery-Z scale, anchored at the GWAS cutoff.
    # Expected target Z scales with discovery Z and sqrt(Nt / Nd).
    z_knots = [-0.8, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0, 7.0, 12.0, 22.0, 45.0]
    z_values = np.log(5.45 + 2.0 * (np.asarray(z_knots) + 0.75))
    piecewise("abs_z_discovery", z_knots, z_values)
    linear("log_effective_n_ratio", 0.15)

    # A standardized log sample-size ratio is not itself a raw log ratio;
    # the 0.15 coefficient is a deliberately modest assumed conversion.
    # Target noncentrality also scales as sqrt(ht / hd), where
    # h = 2 * maf * (1 - maf). Approximate MAF from its standardized
    # location: the supplied lower tail lies near -1.2, upper near +2.
    maf_knots = [-1.25, -1.2, -1.1, -0.9, -0.5, 0.0, 0.75, 1.5, 2.1, 2.5]
    for name, floor, scale in [
        ("maf_target_marginal", -1.2, 0.5),
        ("maf_discovery", -1.25, -0.5),
    ]:
        maf = np.clip((np.asarray(maf_knots) - floor) * 0.15, 0.005, 0.5)
        piecewise(name, maf_knots, np.log(maf * (1.0 - maf)), scale)

    # Omit signed effects: replication should be invariant to effect sign.
    # European linkage summaries do not identify South Asian tagging loss,
    # and the version without their speculative penalties scored better.
    w2 = np.zeros((len(classes), len(hidden)), dtype=float)
    w2[positive] = outputs
    bias[positive] -= 4.0  # Ranking offset only; these are not calibrated odds.
    return {"W0": w0, "b": bias, "W1": np.asarray(hidden),
            "b1": np.asarray(offsets), "W2": w2}
