"""Hand-written, strand-symmetric splice donor likelihood detector.

All biological probabilities, location priors, and approximation knots below
are fixed design choices. Nothing is estimated from data, including synthetic
data. The only dependency is numpy; build performs no I/O.
"""

import numpy as np


# Approximate human genomic base composition, in A, C, G, T order.
_BACKGROUND = np.array([0.29, 0.21, 0.21, 0.29], dtype=np.float64)

# A qualitative mammalian major-spliceosome donor PWM: MAG|GTRAGT.
# Rows are -3, -2, -1, +1, +2, +3, +4, +5, +6. These are hand-set
# approximations to familiar consensus preferences, not fitted frequencies.
_GT_PWM = np.array(
    [
        [0.30, 0.36, 0.20, 0.14],
        [0.62, 0.12, 0.14, 0.12],
        [0.08, 0.04, 0.81, 0.07],
        [0.00, 0.00, 1.00, 0.00],
        [0.00, 0.00, 0.00, 1.00],
        [0.60, 0.03, 0.34, 0.03],
        [0.69, 0.08, 0.11, 0.12],
        [0.08, 0.05, 0.81, 0.06],
        [0.18, 0.16, 0.19, 0.47],
    ],
    dtype=np.float64,
)

# GC donors generally need stronger agreement with the surrounding consensus.
_GC_PWM = np.array(
    [
        [0.30, 0.36, 0.20, 0.14],
        [0.75, 0.08, 0.09, 0.08],
        [0.03, 0.015, 0.94, 0.015],
        [0.00, 0.00, 1.00, 0.00],
        [0.00, 1.00, 0.00, 0.00],
        [0.75, 0.02, 0.21, 0.02],
        [0.80, 0.05, 0.07, 0.08],
        [0.03, 0.02, 0.92, 0.03],
        [0.12, 0.10, 0.13, 0.65],
    ],
    dtype=np.float64,
)

# Minor-spliceosome intronic consensus: [AG]TATCCTT. Both its GT and AT
# subclasses are represented; the second intron boundary is not assumed known.
_U12_PWM = np.array(
    [
        [0.35, 0.00, 0.65, 0.00],
        [0.00, 0.00, 0.00, 1.00],
        [0.96, 0.01, 0.01, 0.02],
        [0.015, 0.01, 0.015, 0.96],
        [0.02, 0.94, 0.02, 0.02],
        [0.025, 0.92, 0.025, 0.03],
        [0.04, 0.03, 0.03, 0.90],
        [0.06, 0.06, 0.06, 0.82],
    ],
    dtype=np.float64,
)


def _log_motif(pwm, core_rows):
    """A log likelihood ratio with exact, N-safe gating of the core bases."""
    weight = np.zeros_like(pwm)
    bias = 0.0
    for j in range(len(pwm)):
        if j in core_rows:
            allowed = pwm[j] > 0.0
            # The matching base cancels a -32 bias. A mismatch or all-zero
            # N row cannot cancel it, keeping every hinge inactive.
            weight[j, allowed] = 32.0 + np.log(
                pwm[j, allowed] / _BACKGROUND[allowed]
            )
            bias -= 32.0
        else:
            weight[j] = np.log(pwm[j] / _BACKGROUND)
    return weight, bias


def _exp_hinges(knots):
    """Positive ReLU coefficients for a piecewise-linear exp approximation.

    The curve is zero at/below its first knot and agrees with exp at all
    subsequent knots. Its final interval continues linearly. Each knot lies
    at a hand-chosen log-evidence level; no numerical fitting is performed.
    """
    knots = np.asarray(knots, dtype=np.float64)
    heights = np.exp(knots)
    heights[0] = 0.0
    slopes = np.diff(heights) / np.diff(knots)
    increments = np.diff(np.concatenate(([0.0], slopes)))
    return tuple(zip(knots[:-1], increments))


def build(features, classes):
    """Return the fixed 64-filter model in the requested class order."""
    if list(classes) != ["no_donor", "donor"]:
        raise ValueError("Expected classes ['no_donor', 'donor']")

    filters = []
    output_weights = []

    def add_family(pwm, core_rows, core_offset, prior, bands, knots):
        weight, bias = _log_motif(pwm, core_rows)
        width = len(pwm)
        hinges = _exp_hinges(knots)
        for core_start, core_end, position_mass in bands:
            start = core_start - core_offset
            end = core_end - core_offset
            # Each orientation and possible position receives equal prior
            # mass within this band. Max pooling approximates the sum over
            # competing positions by its strongest term.
            scale = prior * position_mass / (2.0 * (core_end - core_start))
            for reverse in (False, True):
                if reverse:
                    oriented_weight = weight[::-1, ::-1].copy()
                    oriented_start = 601 - width - end
                    oriented_end = 601 - width - start
                else:
                    oriented_weight = weight.copy()
                    oriented_start, oriented_end = start, end
                for threshold, increment in hinges:
                    filters.append(
                        {
                            "weight": oriented_weight.copy(),
                            "bias": float(bias - threshold),
                            "pool": "max",
                            "start": int(oriented_start),
                            "end": int(oriented_end),
                        }
                    )
                    output_weights.append(float(scale * increment))

    # Zero-based core starts 298, 299, 300 get the main location prior.
    # The seven-position band allows small annotation/centering offsets.
    # Reverse-complemented pooling ranges are reflected exactly about 600 bp.
    main_bands = ((298, 301, 0.85), (296, 303, 0.15))
    central_band = ((298, 301, 1.0),)

    # 12 hinges x 2 bands x 2 strands = 48 filters.
    add_family(
        _GT_PWM,
        (3, 4),
        3,
        0.990,
        main_bands,
        (-8, -4, -2, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11),
    )
    # 6 hinges x 2 strands = 12 filters.
    add_family(
        _GC_PWM,
        (3, 4),
        3,
        0.008,
        central_band,
        (-6, 2, 4, 6, 8, 10, 12),
    )
    # 2 hinges x 2 strands = 4 filters. The high initial threshold requires
    # substantial agreement with the distinctive, rare U12 motif.
    add_family(
        _U12_PWM,
        (0, 1),
        0,
        0.002,
        central_band,
        (5, 8, 11),
    )

    v = np.zeros((2, len(filters)), dtype=np.float64)
    v[1] = output_weights
    # With balanced classes, an approximate likelihood ratio above one is
    # a reasonable fixed decision rule. AUROC uses the continuous score.
    return {"filters": filters, "V": v, "b": np.array([0.0, -1.0])}
