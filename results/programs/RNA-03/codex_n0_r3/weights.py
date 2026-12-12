"""Hand-specified RBFOX2 sequence model; no training or data access.

The dominant prior is recognition of (U)GCAUG. Smaller terms describe
site multiplicity, broad positional enrichment, and weak motif variants.
All coefficients are fixed biological heuristics, not fitted affinities.
"""

import numpy as np


def build(features, classes):
    """Return convolutional filters and two class-score rows."""
    bases = "ACGU"
    length = 101
    filters = []
    coefficients = []

    def add(weight, bias, coefficient, pool="max", radius=None):
        weight = np.asarray(weight, dtype=np.float64)
        width = weight.shape[0]
        positions = length - width + 1
        start, end = 0, positions
        if radius is not None:
            # Restrict the motif's midpoint, not its first nucleotide.
            midpoint_offset = (width - 1) / 2.0
            start = max(0, int(np.ceil(50 - radius - midpoint_offset)))
            end = min(positions, int(np.floor(50 + radius - midpoint_offset)) + 1)
        filters.append(
            {
                "weight": weight,
                "bias": float(bias),
                "pool": pool,
                "start": start,
                "end": end,
            }
        )
        # Convert mean pooling to a sum, so each additional site has the
        # stated coefficient regardless of motif length or pooling range.
        scale = end - start if pool == "mean" else 1
        coefficients.append(float(coefficient * scale))

    def motif_features(weight, bias, presence, count, broad, central):
        add(weight, bias, presence)
        add(weight, bias, count, pool="mean")
        add(weight, bias, broad, radius=36)
        add(weight, bias, central, radius=20)

    # Integer match scores make these exact indicators: a full match
    # activates at 1, and any mismatch activates at 0 after ReLU.
    # The upstream U supplies a substantial bonus; the downstream U is
    # only a slight preference. All three motifs remain detectable at edges.
    exact_motifs = (
        ("GCAUG",   2.00, 0.35, 0.180, 0.220),
        ("UGCAUG",  0.80, 0.10, 0.070, 0.080),
        ("UGCAUGU", 0.12, 0.02, 0.010, 0.020),
    )
    for motif, presence, count, broad, central in exact_motifs:
        weight = np.zeros((len(motif), 4), dtype=np.float64)
        for position, base in enumerate(motif):
            weight[position, bases.index(base)] = 1.0
        motif_features(weight, 1 - len(motif), presence, count, broad, central)

    # Low-confidence affinity approximations. Both core guanines are
    # obligatory; changing the central A or U is given a small residual
    # response. C changes receive only a trace response. Two core changes
    # cannot activate. These penalties encode qualitative specificity,
    # without claiming measured dissociation constants for the variants.
    core = "GCAUG"
    mismatch_penalties = (1.05, 0.95, 0.80, 0.85, 1.10)
    core_weight = np.empty((5, 4), dtype=np.float64)
    for position, (base, penalty) in enumerate(zip(core, mismatch_penalties)):
        core_weight[position, :] = -penalty
        core_weight[position, bases.index(base)] = 0.0
    motif_features(core_weight, 1.0, 0.20, 0.020, 0.015, 0.020)

    # For the six-base approximation, an upstream U preserves the full
    # response. A different upstream base leaves 0.65 for an exact core,
    # but eliminates the small responses from core substitutions.
    upstream = np.full((1, 4), -0.35, dtype=np.float64)
    upstream[0, bases.index("U")] = 0.0
    hexamer_weight = np.concatenate((upstream, core_weight), axis=0)
    motif_features(hexamer_weight, 1.0, 0.35, 0.025, 0.025, 0.035)

    # A tiny, motif-dependent U-flank preference. The activation is the
    # fraction of U in the six bases on each side of an EXACT GCAUG.
    # A core mismatch costs 2, exceeding the maximum flank reward of 1.
    # This is a local sequence tie-breaker, not a structure prediction.
    flank_width = 6
    context_weight = np.zeros((2 * flank_width + len(core), 4), dtype=np.float64)
    context_weight[:flank_width, bases.index("U")] = 1.0 / (2 * flank_width)
    context_weight[flank_width + len(core):, bases.index("U")] = 1.0 / (2 * flank_width)
    for position, base in enumerate(core):
        context_weight[flank_width + position, :] = -2.0
        context_weight[flank_width + position, bases.index(base)] = 0.0
    add(context_weight, 0.0, 0.120)
    add(context_weight, 0.0, 0.015, pool="mean")

    # The task supplies classes in this order. Keep the score difference
    # explicit. The intercept reflects the 1:4 class prior; it does not
    # affect ranking and the scores are not claimed to be calibrated.
    if list(classes) != ["not_enriched", "bound"]:
        raise ValueError("Expected classes ['not_enriched', 'bound']")
    v = np.zeros((2, len(filters)), dtype=np.float64)
    v[1, :] = coefficients
    return {
        "filters": filters,
        "V": v,
        "b": np.array([0.0, -1.3862943611198906], dtype=np.float64),
    }
