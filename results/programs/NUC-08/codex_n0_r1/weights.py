"""Hand-specified sequence priors for H3K36me3 in human gene bodies.

No parameters are learned. All pooling spans the whole available window,
and each directional motif has an equally weighted reverse complement.
"""

from math import comb

import numpy as np


def build(features, classes):
    """Return a deterministic, 39-filter model using A/C/G/T input columns."""
    labels = list(classes)
    if len(labels) != 2 or set(labels) != {"no_H3K36me3", "H3K36me3"}:
        raise ValueError("Expected no_H3K36me3 and H3K36me3 classes")

    filters = []
    coefficients = []
    intercept = 0.0
    # A rough human sequence reference, not an estimate from benchmark data.
    reference_gc = 0.44
    background = np.array([0.28, 0.22, 0.22, 0.28], dtype=np.float64)
    complement = np.array([3, 2, 1, 0])
    alphabet = {base: i for i, base in enumerate("ACGT")}

    def add(weight, bias, coefficient, reference=0.0):
        nonlocal intercept
        weight = np.asarray(weight, dtype=np.float64)
        filters.append({
            "weight": weight.copy(),
            "bias": float(bias),
            "pool": "mean",
            "start": 0,
            "end": 1001 - len(weight),
        })
        coefficients.append(float(coefficient))
        intercept -= coefficient * reference

    def reverse_complement(weight):
        return weight[::-1, :][:, complement].copy()

    def hinge_reference(probability, threshold, width=32):
        # Exact expectation under a stated independent-base reference.
        # This is an analytic centering rule, not fitting to synthetic data.
        return sum(
            comb(width, count)
            * probability ** count
            * (1.0 - probability) ** (width - count)
            * max(count / width - threshold, 0.0)
            for count in range(width + 1)
        )

    def composition_hinge(bases, threshold, coefficient):
        row = np.zeros(4, dtype=np.float64)
        for base in bases:
            row[alphabet[base]] = 1.0 / 32.0
        probability = sum(background[alphabet[base]] for base in bases)
        add(
            np.tile(row, (32, 1)),
            -threshold,
            coefficient,
            hinge_reference(probability, threshold),
        )

    def exact_motif(motif, coefficient, both_strands=True):
        weight = np.zeros((len(motif), 4), dtype=np.float64)
        for position, base in enumerate(motif):
            weight[position, alphabet[base]] = 1.0
        reference = float(np.prod([background[alphabet[b]] for b in motif]))
        # Activation is exactly one for a complete match and zero otherwise.
        add(weight, 1.0 - len(motif), coefficient, reference)
        rc = reverse_complement(weight)
        if both_strands and not np.array_equal(weight, rc):
            add(rc, 1.0 - len(motif), coefficient, reference)

    def splice_pwm(probabilities, threshold, coefficient):
        # These are deliberately approximate consensus preferences, specified
        # by hand below; they are not a database PWM or a fitted parameter set.
        probabilities = np.asarray(probabilities, dtype=np.float64)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        log_odds = np.log(probabilities / 0.25)
        row_minimum = log_odds.min(axis=1)
        # A row offset preserves scores for known bases and makes N behave
        # like the least preferred base instead of supplying a consensus hit.
        weight = log_odds - row_minimum[:, None]
        bias = float(row_minimum.sum() - threshold)
        add(weight, bias, coefficient)
        add(reverse_complement(weight), bias, coefficient)

    # Broad composition is the strongest prior: active, exon-rich gene bodies
    # tend to be more GC-rich than inactive, gene-poor sequence.
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, 12.0, reference_gc)
    composition_hinge("CG", 0.625, -6.0)
    composition_hinge("AT", 0.750, -3.0)

    # A weak CpG-depletion contrast: 6 * (SS / 4 - CpG), where S is C or G.
    # This limits the benefit assigned to CpG-rich promoter-like sequence.
    # The references reflect a rough methylated human genomic background.
    add([[0, 1, 0, 0], [0, 0, 1, 0]], -1.0, -6.0, 0.015)
    add([[0, 1, 1, 0], [0, 1, 1, 0]], -1.0, 1.5, 0.200)

    # Penalize low-complexity sequence gently, with a stronger correction for
    # GC homopolymers that would otherwise receive a large composition bonus.
    exact_motif("AAAAAA", -8.0)
    exact_motif("CCCCCC", -16.0)
    # Include both phases of all six distinct two-base tandem repeats.
    # Reverse complements supplied by the helper give twelve filters total.
    for motif in (
        "ATATATAT", "TATATATA", "ACACACAC", "CACACACA",
        "AGAGAGAG", "GAGAGAGA", "CGCGCGCG", "GCGCGCGC",
    ):
        exact_motif(motif, -5.0)
    composition_hinge("AG", 0.8125, -1.5)
    composition_hinge("CT", 0.8125, -1.5)

    # A canonical major-spliceosome donor: approximately MAG|GTRAGT.
    # Strongly conserved GT bases must be present to exceed the threshold.
    splice_pwm([
        [0.30, 0.40, 0.20, 0.10],
        [0.65, 0.10, 0.15, 0.10],
        [0.08, 0.02, 0.85, 0.05],
        [0.001, 0.001, 0.997, 0.001],
        [0.001, 0.001, 0.001, 0.997],
        [0.55, 0.03, 0.38, 0.04],
        [0.70, 0.08, 0.12, 0.10],
        [0.08, 0.05, 0.82, 0.05],
        [0.15, 0.12, 0.10, 0.63],
    ], threshold=6.0, coefficient=80.0)

    # An acceptor: a pyrimidine-rich tract followed by NCAG|G.
    # The tract and boundary must jointly supply substantial evidence.
    splice_pwm(
        [[0.08, 0.38, 0.07, 0.47]] * 12 + [
            [0.25, 0.25, 0.25, 0.25],
            [0.05, 0.75, 0.05, 0.15],
            [0.997, 0.001, 0.001, 0.001],
            [0.001, 0.001, 0.997, 0.001],
            [0.25, 0.10, 0.55, 0.10],
        ],
        threshold=7.0,
        coefficient=35.0,
    )

    # Weak support from purine-rich exonic-splicing-enhancer-like hexamers.
    # Each exact occurrence contributes about 0.025 score units; no single
    # short sequence is treated as an H3K36me3 recognition motif.
    for motif in ("GAAGAA", "AAGAAG", "GAGAAG", "GAGGAG", "GGAGGA", "GAAGAG"):
        exact_motif(motif, 25.0)

    coefficients = np.asarray(coefficients, dtype=np.float64)
    positive = labels.index("H3K36me3")
    negative = labels.index("no_H3K36me3")
    output = np.zeros((2, len(filters)), dtype=np.float64)
    output[positive] = 0.5 * coefficients
    output[negative] = -0.5 * coefficients
    bias = np.zeros(2, dtype=np.float64)
    bias[positive] = 0.5 * intercept
    bias[negative] = -0.5 * intercept
    return {"filters": filters, "V": output, "b": bias}
