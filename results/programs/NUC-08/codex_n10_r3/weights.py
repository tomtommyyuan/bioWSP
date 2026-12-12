"""Hand-written H3K36me3 sequence proxy: GC coverage and splice context.

All constants are manually specified. No data access, fitting, or randomness.
Class order: no_H3K36me3, H3K36me3.
"""

import numpy as np


def build(features, classes):
    filters, coefficients = [], []

    def add(weight, coefficient, bias=0.0, pool="mean"):
        weight = np.asarray(weight, dtype=np.float64)
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": 0,
            "end": 1001 - len(weight),
        })
        coefficients.append(float(coefficient))

    allowed = {
        "A": "A", "C": "C", "G": "G", "T": "T",
        "M": "AC", "R": "AG", "Y": "CT", "N": "ACGT",
    }

    def motif(sequence, coefficient, slack=0.0):
        weight = np.array([
            [float(base in allowed[code]) for base in "ACGT"]
            for code in sequence
        ])
        bias = -(len(sequence) - 1.0 - slack)
        add(weight, coefficient, bias, "max")
        reverse = weight[::-1, ::-1]
        if not np.array_equal(weight, reverse):
            add(reverse, coefficient, bias, "max")

    # Whole-window composition is a proxy for transcriptionally active DNA.
    add([[0.0, 1.0, 1.0, 0.0]], 4.0)

    # H3K36me3 is associated with transcribed gene bodies and splicing. Weak,
    # capped motif support supplements composition. Both strands are included.
    motif("MAGGTRAGT", 0.10, slack=1.0)
    motif("YYYYYYNCAG", 0.10)
    for sequence in ("GAAGAA", "AAGAAG", "GAGGAG", "GGAGGA", "AGAAGA", "CAGCAG"):
        motif(sequence, 0.02)

    # Together these filters measure a local GC ramp: zero at <=10 GC bases,
    # one at >=20 GC bases per 32 bp. Mean pooling measures its coverage.
    local_gc = np.tile([0.0, 1.0, 1.0, 0.0], (32, 1))
    add(local_gc, 0.4, bias=-10.0)
    add(local_gc, -0.4, bias=-20.0)

    return {
        "filters": filters,
        "V": np.array([np.zeros(len(filters)), coefficients], dtype=np.float64),
        # 45% GC reference (-3.6), plus a prior incidental-motif allowance (-0.15).
        "b": np.array([0.0, -3.75], dtype=np.float64),
    }
