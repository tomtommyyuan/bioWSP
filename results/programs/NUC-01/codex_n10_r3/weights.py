"""Hand-specified, strand-symmetric human splice donor motif detector."""

import numpy as np


def build(features, classes):
    # Approximate human donor frequencies for positions -3,-2,-1,+1,...,+6.
    # Columns are A,C,G,T. All values are biological priors, never fitted.
    frequencies = np.array([
        [0.35, 0.35, 0.19, 0.11],
        [0.60, 0.13, 0.12, 0.15],
        [0.09, 0.03, 0.80, 0.08],
        [0.0004, 0.00005, 0.9995, 0.00005],
        [0.0005, 0.0070, 0.0005, 0.9920],
        [0.55, 0.025, 0.40, 0.025],
        [0.70, 0.08, 0.12, 0.10],
        [0.08, 0.05, 0.82, 0.05],
        [0.15, 0.16, 0.20, 0.49],
    ], dtype=np.float64)
    background = np.array([0.27, 0.23, 0.23, 0.27])
    # Weak composition priors: coding exon GC=52%, intron GC=42%.
    # Extend the core to twelve exonic and twenty intronic bases (width 32).
    frequencies = np.vstack([
        np.tile([0.24, 0.26, 0.26, 0.24], (9, 1)),
        frequencies,
        np.tile([0.29, 0.21, 0.21, 0.29], (14, 1)),
    ])
    pwm = np.log(frequencies / background)

    # The central base (index 300) is exonic: boundaries 301 forward, 300 reverse.
    # On the reverse strand, +20 is the leftmost base of the extended motif.
    # A convex piecewise-linear approximation to exp(log likelihood ratio).
    # ReLU hinges implement interpolation exactly; no parameters are fitted.
    # Summing the two strand likelihoods is the equal-prior mixture model.
    knots = np.array([
        -30.0, -20.0, -15.0, -12.0, -10.0, -8.0, -6.0,
        -5.0, -4.0, -3.0, -2.0, -1.0, 0.0,
        0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5,
        5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5,
    ])
    slopes = np.diff(np.exp(knots)) / np.diff(knots)
    slope_changes = np.diff(np.r_[0.0, slopes])
    filters = []
    coefficients = []
    for weight, start in [(pwm, 289), (pwm[::-1, ::-1].copy(), 280)]:
        for knot, coefficient in zip(knots[:-1], slope_changes):
            filters.append({"weight": weight.copy(), "bias": float(-knot),
                            "pool": "max", "start": start, "end": start + 1})
            coefficients.append(float(coefficient))

    # Minor-spliceosome donors have the distinct intronic motif RTATCCTT.
    # Require all eight positions; R is A or G. The exact motif occupies
    # about 1/32768 of uniform sequence, versus a conservative 1/1000 prior
    # for this strict subset of minor donors. A match has activation 1/2.
    minor = np.zeros((8, 4), dtype=np.float64)
    for position, bases in enumerate(["AG", "T", "A", "T", "C", "C", "T", "T"]):
        for base in bases:
            minor[position, "ACGT".index(base)] = 1.0
    for weight, start in [(minor, 301), (minor[::-1, ::-1].copy(), 292)]:
        filters.append({"weight": weight, "bias": -7.5, "pool": "max",
                        "start": start, "end": start + 1})
        coefficients.append(2.0 * 0.001 * 32768.0)

    output = np.zeros((2, len(filters)), dtype=np.float64)
    output[classes.index("donor"), :] = coefficients
    intercept = np.zeros(2, dtype=np.float64)
    intercept[classes.index("donor")] = 2.0 * np.exp(knots[0]) - 2.0
    return {"filters": filters, "V": output, "b": intercept}
