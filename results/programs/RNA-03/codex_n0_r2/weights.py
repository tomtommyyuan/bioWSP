"""Hand-set RBFOX2 recognition rules; no training or external inputs."""

import numpy as np


def build(features, classes):
    """Return a sequence-only model in the requested class order."""
    filters = []
    coefficients = []
    alphabet = "ACGU"

    def add(weight, bias, coefficient, pool="max", radius=None):
        weight = np.asarray(weight, dtype=np.float64)
        width = weight.shape[0]
        start, end = 0, 102 - width
        if radius is not None:
            # Use the motif's midpoint, not its first nucleotide, for distance.
            midpoint_offset = (width - 1) / 2.0
            start = max(start, int(np.ceil(50 - radius - midpoint_offset)))
            end = min(end, int(np.floor(50 + radius - midpoint_offset)) + 1)
        filters.append(
            dict(weight=weight, bias=float(bias), pool=pool, start=start, end=end)
        )
        coefficients.append(float(coefficient))

    def exact(motif, coefficient, pool="max", radius=None):
        weight = np.zeros((len(motif), 4), dtype=np.float64)
        for position, base in enumerate(motif):
            weight[position, alphabet.index(base)] = 1.0
        # Exactly one on a match, zero on every mismatch after the ReLU.
        if pool == "mean":
            # Convert mean activation into a count of exact motif occurrences.
            coefficient *= 102 - len(motif)
        add(weight, 1 - len(motif), coefficient, pool, radius)

    # The recognition core is informative with any upstream nucleotide.
    # A separate six-base detector gives the preferred upstream U extra credit.
    exact("GCAUG", 2.35)
    exact("UGCAUG", 1.15)

    # Small, cumulative positional bonuses. Every position remains eligible for
    # the stronger whole-window features above, including both sequence edges.
    for radius, core_bonus, canonical_bonus in (
        (40, 0.06, 0.03),
        (30, 0.09, 0.04),
        (20, 0.12, 0.05),
        (10, 0.15, 0.06),
    ):
        exact("GCAUG", core_bonus, radius=radius)
        exact("UGCAUG", canonical_bonus, radius=radius)

    # Additional sites give modest evidence for local binding-site clusters.
    exact("GCAUG", 0.30, pool="mean")
    exact("UGCAUG", 0.12, pool="mean")

    # A deliberately weak, hand-specified affinity proxy breaks ties among
    # sequences lacking an exact site. These are qualitative mismatch costs,
    # not a measured PWM. The core G/C/G positions receive the largest costs;
    # a pyrimidine substitution at the core U receives a smaller cost.
    # Columns: A, C, G, U. A perfect UGCAUG site activates at 1.8.
    affinity = np.array(
        [
            [-0.35, -0.25, -0.30, 0.00],
            [-1.80, -2.10, 0.00, -2.10],
            [-1.90, 0.00, -1.90, -1.50],
            [0.00, -1.50, -1.25, -1.50],
            [-1.40, -1.10, -1.50, 0.00],
            [-1.70, -2.00, 0.00, -1.80],
        ],
        dtype=np.float64,
    )
    add(affinity, 1.80, 0.35)
    add(affinity, 1.80, 0.05, radius=30)
    add(affinity, 1.80, 0.05, radius=15)

    class_names = list(classes)
    negative = class_names.index("not_enriched")
    positive = class_names.index("bound")
    V = np.zeros((2, len(filters)), dtype=np.float64)
    V[positive] = coefficients
    b = np.zeros(2, dtype=np.float64)
    # Prior log odds for the specified 20% prevalence. This does not affect
    # ranking and is not a claim of empirical probability calibration.
    b[positive] = -1.3862943611198906
    b[negative] = 0.0
    return dict(filters=filters, V=V, b=b)
