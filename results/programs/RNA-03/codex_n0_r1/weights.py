import numpy as np


def build(features, classes):
    """Hand-written RBFOX2 recognition model; class order is specified by TASK.md.

    No examples, files, random numbers, or learned parameters are used here.
    All coefficients are fixed biological heuristics, not fitted affinities.
    """
    del features, classes
    alphabet = {base: column for column, base in enumerate("ACGU")}
    filters = []
    coefficients = []

    def interval(width, radius):
        # Apply the positional preference to the motif's midpoint. Coordinates
        # refer to the transcript strand; do not scan the reverse complement.
        offset = (width - 1) / 2.0
        start = max(0, int(np.ceil(50.0 - radius - offset)))
        end = min(102 - width, int(np.floor(50.0 + radius - offset)) + 1)
        return start, end

    def add(weight, bias, pool, radius, coefficient, count=False):
        start, end = interval(len(weight), radius)
        filters.append({
            "weight": weight.copy(),
            "bias": float(bias),
            "pool": pool,
            "start": start,
            "end": end,
        })
        # Mean pooling times the number of positions is a count (or a sum of
        # soft activations). Thus a coefficient has the same per-site meaning
        # for different filter widths and scan intervals.
        coefficients.append(float(coefficient * (end - start) if count else coefficient))

    # The five-base core provides the main evidence. Its preferred upstream U
    # adds evidence, rather than making the core invisible in another context.
    # An exact filter emits 1 for a match and 0 for any number of mismatches.
    specifications = (
        ("GCAUG", (2.40, 0.12, 0.16, 0.16, 0.08), 0.42, 0.10),
        ("UGCAUG", (1.25, 0.06, 0.08, 0.08, 0.04), 0.21, 0.05),
    )
    radii = (50, 40, 30, 20, 10)
    for motif, positional_weights, count_weight, central_count_weight in specifications:
        weight = np.zeros((len(motif), 4), dtype=np.float64)
        for position, base in enumerate(motif):
            weight[position, alphabet[base]] = 1.0
        bias = 1.0 - len(motif)
        for radius, coefficient in zip(radii, positional_weights):
            add(weight, bias, "max", radius, coefficient)
        add(weight, bias, "mean", 50, count_weight, count=True)
        add(weight, bias, "mean", 30, central_count_weight, count=True)

    # A small affinity-like fallback breaks some ties between motif-negative
    # windows. The leading U is less essential than the GCAUG core; core Gs
    # and C receive somewhat larger mismatch costs. These costs only express
    # a conservative qualitative preference and are not measured energies.
    # At most one core substitution can activate this filter. Exact matches
    # still receive the much larger, separate contributions above.
    penalties = (0.35, 1.40, 1.20, 1.00, 1.00, 1.40)
    soft_weight = np.empty((6, 4), dtype=np.float64)
    for position, (base, penalty) in enumerate(zip("UGCAUG", penalties)):
        soft_weight[position, :] = -penalty
        soft_weight[position, alphabet[base]] = 0.0
    add(soft_weight, 1.50, "max", 50, 0.35)
    add(soft_weight, 1.50, "max", 30, 0.10)

    # The intercept records the supplied 1:4 class odds. Absolute probabilities
    # are not calibrated; this constant has no effect on the target ranking.
    V = np.zeros((2, len(filters)), dtype=np.float64)
    V[1, :] = np.asarray(coefficients, dtype=np.float64)
    b = np.array([0.0, np.log(0.20 / 0.80)], dtype=np.float64)
    return {"filters": filters, "V": V, "b": b}
