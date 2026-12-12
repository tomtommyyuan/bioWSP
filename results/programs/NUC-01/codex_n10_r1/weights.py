import numpy as np


def build(features, classes):
    """Hand-specified donor log odds; no training or data-dependent constants."""
    if list(classes) != ['no_donor', 'donor']:
        raise ValueError('Expected no_donor, donor class order')

    # Approximate human U2 donor preferences at -3,-2,-1,+1,...,+6.
    # Columns are A,C,G,T. The major consensus is MAG|GTRAGT.
    probabilities = np.array([
        [0.35, 0.35, 0.18, 0.12],
        [0.60, 0.13, 0.12, 0.15],
        [0.10, 0.03, 0.80, 0.07],
        [0.001, 0.001, 0.997, 0.001],
        [0.002, 0.008, 0.002, 0.988],
        [0.59, 0.035, 0.35, 0.025],
        [0.70, 0.08, 0.12, 0.10],
        [0.08, 0.04, 0.82, 0.06],
        [0.15, 0.12, 0.18, 0.55],
    ], dtype=float)
    # The minor spliceosome recognizes [AG]TATCCTT, including AT-AC introns.
    # These introns are roughly a few per thousand of human introns.
    minor_probabilities = np.array([
        [0.30, 0.001, 0.698, 0.001],
        [0.001, 0.001, 0.001, 0.997],
        [0.96, 0.01, 0.02, 0.01],
        [0.01, 0.01, 0.01, 0.97],
        [0.01, 0.97, 0.01, 0.01],
        [0.02, 0.90, 0.02, 0.06],
        [0.02, 0.02, 0.02, 0.94],
        [0.06, 0.02, 0.02, 0.90],
    ], dtype=float)
    filters, coefficients = [], []
    tail = 0.0
    for probabilities, upstream, prior, knots in (
        (probabilities, 3, 0.995, range(-8, 9)),
        (minor_probabilities, 0, 0.005, range(-4, 11)),
    ):
        # Human genomic DNA is approximately 40% GC.
        weight = np.log(probabilities / np.array([0.30, 0.20, 0.20, 0.30]))
        # Center nucleotide 300 is the last exonic base in transcription
        # order. Reflect about that nucleotide for the opposite strand.
        start = 301 - upstream
        reverse_start = 601 - len(weight) - start
        for motif, left in ((weight, start),
                            (weight[::-1, ::-1].copy(), reverse_start)):
            # Fixed integer-grid interpolation of exp(s-4) via ReLU hinges.
            # The readout marginalizes over strand and spliceosome type.
            previous_slope = 0.0
            for knot in knots:
                slope = np.exp(knot - 4.0) * np.expm1(1.0)
                filters.append(dict(weight=motif + 2.0,
                                    bias=-2.0 * len(motif) - knot,
                                    pool='mean', start=left, end=left + 1))
                coefficients.append(0.5 * prior * (slope - previous_slope))
                previous_slope = slope
        tail += prior * np.exp(knots.start - 4.0)
    # The +2 row offset and matching bias preserve all A/C/G/T scores,
    # while making a missing (all-zero) base contribute -2 log-odds units.
    return dict(filters=filters,
                V=np.array([np.zeros(len(filters)), coefficients]),
                b=np.array([0.0, -np.exp(-4.0) + tail]))
