"""Hand-specified human splice-acceptor sequence model; no training or I/O."""

import numpy as np


def build(features, classes):
    """Return an orientation-symmetric bank of 64 fixed convolution filters.

    Coordinates below are relative to the first exonic nucleotide (boundary).
    Thus the canonical intronic AG occupies positions -2 and -1.
    All probabilities and coefficients are biological priors, not estimates
    from either benchmark data or synthetic examples.
    """
    class_names = list(classes)
    if len(class_names) != 2 or set(class_names) != {"no_acceptor", "acceptor"}:
        raise ValueError("Expected no_acceptor and acceptor classes")

    filters = []
    coefficients = []
    complement = [3, 2, 1, 0]

    def add_pair(weight, bias, first_relative, boundaries, coefficient):
        """Add a feature and its exactly reflected reverse-complement feature."""
        weight = np.asarray(weight, dtype=np.float64)
        width = len(weight)
        start = boundaries[0] + first_relative
        end = boundaries[1] + first_relative
        filters.append({"weight": weight, "bias": float(bias), "pool": "max",
                        "start": int(start), "end": int(end)})
        coefficients.append(float(coefficient))
        filters.append({"weight": weight[::-1, complement].copy(),
                        "bias": float(bias), "pool": "max",
                        "start": int(601 - width - end),
                        "end": int(601 - width - start)})
        coefficients.append(float(coefficient))

    # Half-open boundary intervals. Most weight covers the five positions
    # nearest the middle; a narrower interval rewards precise centering.
    # The small outer component tolerates modest annotation offsets.
    location_priors = (((298, 303), 0.70),
                       ((299, 302), 0.25),
                       ((295, 306), 0.05))

    # Exact AG recognition. A missing/unknown base cannot satisfy this gate.
    core = np.zeros((2, 4), dtype=np.float64)
    core[0, 0] = 1.0
    core[1, 2] = 1.0
    for boundaries, location_weight in location_priors:
        add_pair(core.copy(), -1.0, -2, boundaries, 3.4 * location_weight)

    def flank_probabilities(relative):
        # A, C, G, T. These deliberately coarse priors describe the upstream
        # pyrimidine tract, the frequent CAG junction, and a weak exonic G.
        if relative <= -21:
            return (0.16, 0.28, 0.12, 0.44)
        if relative <= -8:
            return (0.08, 0.32, 0.06, 0.54)
        if relative <= -5:
            return (0.10, 0.35, 0.07, 0.48)
        if relative == -4:
            return (0.18, 0.28, 0.14, 0.40)
        if relative == -3:
            return (0.035, 0.680, 0.015, 0.270)
        if relative == 0:
            return (0.25, 0.12, 0.46, 0.17)
        if relative == 1:
            return (0.26, 0.22, 0.30, 0.22)
        if relative == 2:
            return (0.26, 0.24, 0.25, 0.25)
        raise ValueError("Core positions must be handled by the exact AG gate")

    # Three context lengths allow for variable pyrimidine-tract extent.
    # Log odds use a neutral 1/4 background, with a fixed rectifier offset.
    # The 23-base context receives most weight; longer and shorter views
    # supplement it without requiring a uniformly long pyrimidine tract.
    context_priors = ((-29, 0.35), (-20, 0.45), (-11, 0.20))
    for first_relative, context_weight in context_priors:
        weight = np.zeros((3 - first_relative, 4), dtype=np.float64)
        for relative in range(first_relative, 3):
            if relative not in (-2, -1):
                probability = np.asarray(flank_probabilities(relative))
                weight[relative - first_relative] = np.log(probability / 0.25)

        offset = 4.0
        # This bound ensures that even the strongest possible flanks cannot
        # activate a filter if either canonical base is absent (including N).
        flank_upper_bound = np.maximum(weight.max(axis=1), 0.0).sum()
        gate = offset + flank_upper_bound + 1.0
        weight[-2 - first_relative, 0] = gate
        weight[-1 - first_relative, 2] = gate
        bias = offset - 2.0 * gate
        for boundaries, location_weight in location_priors:
            add_pair(weight.copy(), bias, first_relative, boundaries,
                     0.85 * context_weight * location_weight)

    # Weak, AG-gated branch-point support: Y T N A Y, where A is the
    # branch nucleotide. Only distances that fit a <=32-base kernel are
    # represented. Absence is not penalized: many human branch points are
    # farther upstream or diverge from this simplified consensus.
    for distance in range(18, 29):
        first_relative = -distance - 3
        weight = np.zeros((-first_relative, 4), dtype=np.float64)
        for relative, bases, value in (
                (-distance - 3, (1, 3), 0.4),
                (-distance - 2, (3,), 0.8),
                (-distance, (0,), 1.2),
                (-distance + 1, (1, 3), 0.4)):
            weight[relative - first_relative, list(bases)] = value
        # With both AG bases present, the maximum response is 0.6.
        # A missing AG base reduces it by 4, forcing the response to zero.
        weight[-2 - first_relative, 0] = 4.0
        weight[-1 - first_relative, 2] = 4.0
        add_pair(weight, -10.2, first_relative, (298, 303), 0.35)

    # An earlier AG often competes with the candidate acceptor. Detect
    # pairs exactly and penalize them gently, since tandem acceptors exist.
    # Separation 3 means an NAGNAG arrangement; all distances are in bases.
    for separation in range(3, 12):
        first_relative = -2 - separation
        weight = np.zeros((separation + 2, 4), dtype=np.float64)
        weight[0, 0] = 1.0
        weight[1, 2] = 1.0
        weight[-2, 0] = 1.0
        weight[-1, 2] = 1.0
        add_pair(weight, -3.0, first_relative, (298, 303), -0.30)

    output = np.zeros((2, len(filters)), dtype=np.float64)
    output[class_names.index("acceptor")] = coefficients
    intercept = np.zeros(2, dtype=np.float64)
    # A prior-based decision threshold only: it does not change AUROC.
    intercept[class_names.index("acceptor")] = -6.0
    return {"filters": filters, "V": output, "b": intercept}
