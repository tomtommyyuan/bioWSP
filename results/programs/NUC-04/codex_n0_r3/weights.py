"""A hand-specified, position-aware human TATA promoter detector.

All probabilities, thresholds, and coefficients below are fixed biological
priors. There is no parameter estimation, randomness, or external input.
Coordinates are zero based and pooling intervals are half open.
"""

import numpy as np


def build(features, classes):
    if list(classes) != ["no_promoter", "promoter"]:
        raise ValueError("Expected classes: no_promoter, promoter")

    filters = []
    coefficients = []

    def add(weight, bias, start, end, coefficient, pool="max"):
        filters.append(
            {
                "weight": np.asarray(weight, dtype=np.float64).copy(),
                "bias": float(bias),
                "pool": pool,
                "start": int(start),
                "end": int(end),
            }
        )
        coefficients.append(float(coefficient))

    def paired(weight, bias, start, end, coefficient, pool="max"):
        """Reflect a promoter feature about the 60-bp annotated region.

        The plus-strand TSS is 49; reflection maps it to 59 - 49 = 10.
        An entire width-w match starting at t maps to 60 - w - t.
        Reversing both array axes also complements A,C,G,T to T,G,C,A.
        """
        weight = np.asarray(weight, dtype=np.float64)
        width = len(weight)
        add(weight, bias, start, end, coefficient, pool)
        add(
            weight[::-1, ::-1],
            bias,
            61 - width - end,
            61 - width - start,
            coefficient,
            pool,
        )

    # A mildly AT-rich genomic null avoids treating AT composition alone as
    # strong evidence. The consensus is TATAWAWR, with a preference for A
    # at the sixth position. These are deliberately approximate preferences,
    # not a matrix fitted to a motif database or to benchmark examples.
    background = np.array([0.30, 0.20, 0.20, 0.30])
    tata_probabilities = np.array(
        [
            [0.05, 0.03, 0.02, 0.90],
            [0.94, 0.02, 0.01, 0.03],
            [0.08, 0.025, 0.015, 0.88],
            [0.90, 0.02, 0.01, 0.07],
            [0.60, 0.025, 0.015, 0.36],
            [0.73, 0.035, 0.025, 0.21],
            [0.58, 0.04, 0.03, 0.35],
            [0.52, 0.06, 0.36, 0.06],
        ],
        dtype=np.float64,
    )
    tata = np.log(tata_probabilities / background)

    # Nested scans implement a soft positional preference: weak matches
    # need to be near the usual -30 region, while strong matches also count
    # across the wider upstream interval. No start is searched past TSS -10.
    for start, end, threshold, coefficient in (
        (16, 26, 1.4, 0.45),
        (11, 31, 2.7, 0.30),
        (0, 40, 4.0, 0.40),
    ):
        paired(tata, -threshold, start, end, coefficient)

    # Weak GC preferences beside the box distinguish an isolated AT-rich
    # binding site from a long AT repeat. The motif remains the main signal.
    flank = 0.45 * np.log(np.array([0.20, 0.30, 0.30, 0.20]) / background)
    flanked = np.vstack((flank, flank, tata, flank, flank))
    paired(flanked, -3.0, 9, 29, 0.14)

    # Couple the box to weak initiator preferences in the SAME convolution.
    # TATA starts -29, -30, or -31 from a candidate TSS at 47..51. The final
    # three columns favor YYA at TSS-2, TSS-1, and TSS. The width limit permits
    # this joint evidence without a second layer or multiplying pooled scores.
    initiator_left = np.array(
        [
            [0.15, 0.35, 0.15, 0.35],
            [0.10, 0.50, 0.10, 0.30],
            [0.65, 0.10, 0.15, 0.10],
        ]
    )
    initiator_left = np.log(initiator_left / background)
    for distance in (29, 30, 31):
        joint = np.zeros((distance + 1, 4), dtype=np.float64)
        joint[:8] = tata
        joint[distance - 2 : distance + 1] = 0.40 * initiator_left
        paired(joint, -3.2, 47 - distance, 52 - distance, 0.07)

    # A small independent initiator contribution can distinguish similarly
    # scoring boxes. YYANWYY is a broad preference, not a required consensus.
    initiator = np.vstack(
        (
            initiator_left,
            np.zeros((1, 4)),
            np.log(np.array([[0.45, 0.05, 0.05, 0.45]]) / background),
            np.log(np.array([[0.15, 0.35, 0.15, 0.35]]) / background),
            np.log(np.array([[0.15, 0.35, 0.15, 0.35]]) / background),
        )
    )
    paired(initiator, -0.5, 46, 49, 0.08)

    # Composition is deliberately weak: many TATA promoters lack CpG islands.
    # Both features are invariant under reverse complementation of bases 0:60.
    add([[0.0, 1.0, 1.0, 0.0]], 0.0, 0, 60, 0.50, pool="mean")
    add([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        -1.0, 0, 59, 2.0, pool="mean")

    # A small background correction prevents ubiquitous TATA-like sequence
    # elsewhere in an AT-rich window from being entirely cost-free.
    add(tata, -3.5, 60, 293, -0.12)
    add(tata[::-1, ::-1], -3.5, 60, 293, -0.12)

    # Long simple repeats can contain excellent, but incidental, TATA matches.
    # The alternating 16-mer is its own reverse complement. The AT-content
    # feature activates only above 21 AT bases in a 24-base local window.
    alternating = np.zeros((16, 4), dtype=np.float64)
    for j in range(16):
        alternating[j, 3 if j % 2 == 0 else 0] = 1.0
    add(alternating, -12.0, 0, 45, -0.45)
    add(np.tile([1.0, 0.0, 0.0, 1.0], (24, 1)),
        -21.0, 0, 37, -0.45)

    # Only the difference between class logits matters. The intercept is a
    # fixed decision convention; AUROC is unaffected by its value.
    V = np.zeros((2, len(filters)), dtype=np.float64)
    V[1] = coefficients
    return {"filters": filters, "V": V, "b": np.array([0.0, -2.8])}
