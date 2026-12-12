"""Hand-specified human splice donor motifs; no training or data access."""

import numpy as np


# Approximate human U2 donor frequencies, in A,C,G,T order. Rows span
# the last three exonic bases and the first six intronic bases.
DONOR_PWM = np.array([
    [0.28, 0.35, 0.20, 0.17],
    [0.60, 0.12, 0.14, 0.14],
    [0.10, 0.04, 0.80, 0.06],
    [0.003, 0.001, 0.995, 0.001],
    [0.003, 0.010, 0.002, 0.985],
    [0.60, 0.025, 0.35, 0.025],
    [0.70, 0.10, 0.10, 0.10],
    [0.08, 0.04, 0.80, 0.08],
    [0.15, 0.15, 0.15, 0.55],
], dtype=np.float64)

# U12 introns have a strongly conserved (G/A)TATCCTT intronic motif.
MINOR_PWM = np.array([
    [0.30, 0.001, 0.698, 0.001],
    [0.003, 0.003, 0.004, 0.990],
    [0.950, 0.015, 0.020, 0.015],
    [0.015, 0.015, 0.020, 0.950],
    [0.015, 0.950, 0.020, 0.015],
    [0.015, 0.950, 0.020, 0.015],
    [0.050, 0.050, 0.050, 0.850],
    [0.070, 0.060, 0.070, 0.800],
], dtype=np.float64)

# GC donors use the major spliceosome but have stronger flanking consensus.
GC_PWM = np.array([
    [0.25, 0.45, 0.18, 0.12],
    [0.80, 0.06, 0.08, 0.06],
    [0.03, 0.01, 0.95, 0.01],
    [0.002, 0.001, 0.995, 0.002],
    [0.003, 0.990, 0.003, 0.004],
    [0.95, 0.01, 0.03, 0.01],
    [0.95, 0.01, 0.02, 0.02],
    [0.02, 0.01, 0.95, 0.02],
    [0.07, 0.06, 0.07, 0.80],
], dtype=np.float64)


def build(features, classes):
    """Return a small fixed convolutional network in the requested format."""
    # The central base (300, zero-based) is the last exonic base. Thus the
    # forward intron begins at 301 and the reverse-strand intron at 299.
    weight = np.log(DONOR_PWM / 0.25)
    # A mismatch at either invariant GT base must not activate this branch.
    weight[3, [0, 1, 3]] = -20.0
    weight[4, [0, 1, 2]] = -20.0
    filters = [
        {"weight": weight, "bias": 2.0, "pool": "max",
         "start": 298, "end": 299},
        {"weight": weight[::-1, ::-1].copy(), "bias": 2.0, "pool": "max",
         "start": 294, "end": 295},
    ]
    minor_weight = np.log(MINOR_PWM / 0.25)
    minor_bias = 2.0 + np.log(0.003)
    filters.extend([
        {"weight": minor_weight, "bias": float(minor_bias), "pool": "max",
         "start": 301, "end": 302},
        {"weight": minor_weight[::-1, ::-1].copy(), "bias": float(minor_bias),
         "pool": "max", "start": 292, "end": 293},
    ])
    gc_weight = np.log(GC_PWM / 0.25)
    gc_weight[3, [0, 1, 3]] = -20.0
    gc_weight[4, [0, 2, 3]] = -20.0
    gc_bias = 2.0 + np.log(0.007)
    filters.extend([
        {"weight": gc_weight, "bias": float(gc_bias), "pool": "max",
         "start": 298, "end": 299},
        {"weight": gc_weight[::-1, ::-1].copy(), "bias": float(gc_bias),
         "pool": "max", "start": 294, "end": 295},
    ])
    V = np.zeros((2, len(filters)), dtype=np.float64)
    V[classes.index("donor"), :] = 1.0
    b = np.zeros(2, dtype=np.float64)
    b[classes.index("donor")] = -5.0
    return {"filters": filters, "V": V, "b": b}
