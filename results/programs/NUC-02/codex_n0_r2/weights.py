"""Hand-specified human splice-acceptor detector; no training or data access."""

import numpy as np


def build(features, classes):
    """Return a strand-symmetric mixture of gated acceptor motif filters.

    All sequence probabilities below are deliberately approximate biological
    priors, not estimates from this benchmark or from synthetic examples.
    Coordinates are relative to the first exonic base, nominally base 300.
    """
    if list(classes) != ["no_acceptor", "acceptor"]:
        raise ValueError("Expected classes no_acceptor, acceptor, in that order")

    background = np.array([0.29, 0.21, 0.21, 0.29], dtype=np.float64)
    filters = []
    coefficients = []

    def add_pair(weight, bias, start, end, coefficient):
        """Add a filter and its exact reverse-complement counterpart."""
        width = weight.shape[0]
        filters.append({
            "weight": weight.copy(),
            "bias": float(bias),
            "pool": "max",
            "start": int(start),
            "end": int(end),
        })
        coefficients.append(float(coefficient))
        filters.append({
            "weight": weight[::-1, ::-1].copy(),
            "bias": float(bias),
            "pool": "max",
            "start": int(601 - width - end),
            "end": int(601 - width - start),
        })
        coefficients.append(float(coefficient))

    # A convex, piecewise-linear evidence transform. This gives strong support
    # at one site more influence than several weak motif matches. Its hinge
    # coefficients are derived analytically, without any fitted parameters.
    knots = np.array([-6.0, -2.0, 2.0, 6.0, 10.0])
    temperature = 2.5
    heights = np.exp((knots - 4.0) / temperature)
    slopes = np.concatenate((
        np.diff(heights) / np.diff(knots),
        [heights[-1] / temperature],
    ))
    hinge_coefficients = np.diff(np.concatenate(([0.0], slopes)))

    # Three alternative tract lengths. Longer tracts carry more evidence,
    # while the shorter components allow interrupted or compact tracts.
    profiles = (
        (28, 0.60),
        (16, 0.30),
        (10, 0.10),
    )
    canonical_reward = 40.0
    canonical_log_odds = -np.log(background[0] * background[2])

    for upstream, profile_prior in profiles:
        # Include the first two exonic bases: maximal width is 30 bases.
        weight = np.zeros((upstream + 2, 4), dtype=np.float64)
        for row, position in enumerate(range(-upstream, 2)):
            if position == -2:
                weight[row, 0] = canonical_reward  # intronic A
                continue
            if position == -1:
                weight[row, 2] = canonical_reward  # intronic G
                continue

            if position <= -21:
                probabilities = [0.20, 0.25, 0.18, 0.37]
            elif position <= -13:
                if upstream == 16:
                    probabilities = [0.17, 0.29, 0.15, 0.39]
                else:
                    probabilities = [0.12, 0.31, 0.12, 0.45]
            elif position <= -5:
                probabilities = [0.11, 0.34, 0.10, 0.45]
            elif position == -4:
                probabilities = [0.14, 0.38, 0.12, 0.36]
            elif position == -3:
                # The C/T immediately before AG is particularly informative.
                probabilities = [0.06, 0.62, 0.03, 0.29]
            elif position == 0:
                # A weak exonic G preference, not an additional hard gate.
                probabilities = [0.23, 0.17, 0.49, 0.11]
            else:
                probabilities = [0.26, 0.24, 0.26, 0.24]

            weight[row] = np.log(np.asarray(probabilities) / background)

        # Both canonical bases must be observed. A missing/mismatching base
        # loses 40, more than all other positions can supply, even at the
        # lowest hinge. In particular, an all-zero N does not pass the gate.
        gate_bias = canonical_log_odds - 2.0 * canonical_reward

        # Core boundary positions 299..301; a smaller component permits
        # positions 297..303. These nested pools encode a positional prior.
        for radius, location_prior in ((1, 0.85), (3, 0.15)):
            start = 300 - upstream - radius
            end = 300 - upstream + radius + 1
            for knot, hinge_coefficient in zip(knots, hinge_coefficients):
                add_pair(
                    weight,
                    gate_bias - knot,
                    start,
                    end,
                    profile_prior * location_prior * hinge_coefficient,
                )

    # Very small ungated tract evidence breaks ties among sequences lacking
    # an AG anchor. It also supplies limited support for rare noncanonical
    # sites, without competing with the main gated motifs.
    pyrimidines = np.zeros((24, 4), dtype=np.float64)
    pyrimidines[:, 1] = 1.0
    pyrimidines[:, 3] = 1.0
    add_pair(pyrimidines, 0.0, 271, 274, 0.00001)

    output = np.zeros((2, len(filters)), dtype=np.float64)
    output[1] = coefficients
    # This threshold is a hand-set heuristic; AUROC depends only on ranking.
    intercept = np.array([0.0, -1.0], dtype=np.float64)
    return {"filters": filters, "V": output, "b": intercept}
