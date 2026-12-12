"""Hand-specified human splice-acceptor detector in both gene orientations.

All motif frequencies and scoring constants below are biological priors;
there is no training or data access.
"""

import numpy as np


def build(features, classes):
    filters = []
    coefficients = []
    # A flat reference turns the motif priors into base-preference scores.
    background = np.full(4, 0.25)

    def add_pair(weight, bias, start, end, coefficient):
        weight = np.asarray(weight, dtype=float)
        width = len(weight)
        filters.append({"weight": weight, "bias": float(bias),
                        "pool": "max", "start": start, "end": end})
        coefficients.append(coefficient)
        filters.append({"weight": weight[::-1, ::-1].copy(),
                        "bias": float(bias), "pool": "max",
                        "start": 602 - width - end,
                        "end": 602 - width - start})
        coefficients.append(coefficient)

    # Coordinates relative to the first exonic base, nominally position 300.
    # The AG is an exact-match gate; its bonus is removed by the bias.
    # The remaining coefficients approximate log odds versus genomic background.
    pwm = np.zeros((31, 4), dtype=float)  # -28, ..., -1, +1, +2, +3
    for index in range(26):
        relative = index - 28
        if relative <= -21:
            frequencies = (0.20, 0.28, 0.17, 0.35)
        elif relative <= -6:
            frequencies = (0.12, 0.34, 0.10, 0.44)
        elif relative <= -4:
            frequencies = (0.18, 0.34, 0.12, 0.36)
        else:
            frequencies = (0.05, 0.65, 0.03, 0.27)
        pwm[index] = np.log(np.asarray(frequencies) / background)
    pwm[26, 0] = 40.0
    pwm[27, 2] = 40.0
    pwm[28] = np.log(np.asarray((0.25, 0.12, 0.48, 0.15)) / background)
    pwm[29] = np.log(np.asarray((0.24, 0.26, 0.24, 0.26)) / background)

    # An annotated boundary should place AG immediately before position 300.
    add_pair(pwm, -76.0, 272, 273, 1.0)

    core = np.zeros((2, 4), dtype=float)
    core[0, 0] = 1.0
    core[1, 2] = 1.0
    add_pair(core, -1.0, 298, 299, 4.0)

    # The central canonical motif is an OR over orientations. Avoid awarding
    # its full bonus twice when unrelated AG and CT happen to flank the center.
    overlap = np.zeros((5, 4), dtype=float)
    overlap[0, 0] = overlap[1, 2] = 1.0
    overlap[3, 1] = overlap[4, 3] = 1.0
    filters.append({"weight": overlap, "bias": -3.0, "pool": "max",
                    "start": 298, "end": 299})
    coefficients.append(-4.0)

    # A short acceptor consensus complements long, sometimes interrupted tracts.
    short = np.zeros((8, 4), dtype=float)  # -6 through +2
    short[0:3] = np.log(np.asarray((0.14, 0.36, 0.10, 0.40)) / background)
    short[3] = np.log(np.asarray((0.05, 0.65, 0.03, 0.27)) / background)
    short[4, 0] = 20.0
    short[5, 2] = 20.0
    short[6] = pwm[28]
    add_pair(short, -38.0, 294, 295, 0.35)

    # A weak, soft consensus supplies ordering among poor or noncanonical sites
    # that the strict AG-gated filters otherwise assign the same score.
    soft = pwm.copy()
    soft[26] = np.log(np.asarray((0.997, 0.001, 0.001, 0.001)) / background)
    soft[27] = np.log(np.asarray((0.001, 0.001, 0.997, 0.001)) / background)
    add_pair(soft, 8.0, 272, 273, 0.25)

    # The interval downstream of the branch point is usually depleted of AG:
    # another AG can compete with the annotated acceptor. Apply this small
    # penalty only in the orientation with a canonical central dinucleotide.
    for competing_start in range(-20, -3):
        competing = np.zeros((28, 4), dtype=float)
        competing[competing_start + 28, 0] = 1.0
        competing[competing_start + 29, 2] = 1.0
        competing[26, 0] = competing[27, 2] = 20.0
        add_pair(competing, -41.0, 272, 273, -0.75)

    # Rare U12 introns can use AC or AG without a conventional pyrimidine
    # tract. Their conserved TCCTTAAC branch site provides specific evidence.
    # Require the central dinucleotide and at least seven of eight matches.
    for branch_start in range(-27, -17):
        minor = np.zeros((28, 4), dtype=float)
        for offset, base in enumerate("TCCTTAAC"):
            minor[branch_start + 28 + offset, "ACGT".index(base)] = 1.0
        minor[26, 0] = 20.0
        minor[27, 1:3] = 20.0
        add_pair(minor, -46.0, 272, 273, 6.0)

    v = np.zeros((len(classes), len(filters)), dtype=float)
    positive = classes.index("acceptor")
    v[positive] = coefficients
    b = np.zeros(len(classes), dtype=float)
    b[positive] = -9.0
    return {"filters": filters, "V": v, "b": b}
