"""Hand-specified LD-transfer ranking model; no fitting or data access."""

import numpy as np


def build(features, classes):
    """Return a linear score plus a small, deterministic ReLU correction."""
    idx = {name: i for i, name in enumerate(features)}
    required = (
        "source_r2",
        "maf_source_index", "maf_source_tag",
        "maf_target_index", "maf_target_tag",
        "abs_af_shift_index", "abs_af_shift_tag",
        "log1p_distance_bp",
    )
    if len(idx) != len(features) or any(name not in idx for name in required):
        raise ValueError("Expected unique feature names and all model inputs")
    if len(classes) != 2 or set(classes) != {"ld_not_retained", "ld_retained"}:
        raise ValueError("Expected the two LD retention classes")

    def vector(terms):
        out = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            out[idx[name]] = value
        return out

    linear = vector({
        "source_r2": 0.90,
        "log1p_distance_bp": -0.80,
        # A small preference for well-established source LD and for variants
        # that are relatively rarer (and potentially younger) in the target.
        "maf_source_index": 0.075,
        "maf_source_tag": 0.075,
        "maf_target_index": -0.075,
        "maf_target_tag": -0.075,
    })
    rows, biases, effects = [], [], []

    def hinge(terms, bias, effect):
        rows.append(vector(terms))
        biases.append(float(bias))
        effects.append(float(effect))

    # Near-perfect source LD is stronger evidence than merely passing the
    # source selection threshold. Distance remains monotone, with diminishing
    # extra credit for extremely close pairs.
    hinge({"source_r2": 1.0}, -0.75, 0.35)
    hinge({"log1p_distance_bp": -1.0}, -1.75, -0.40)
    hinge({"log1p_distance_bp": 1.0}, -0.75, -0.15)

    # Treat the pair as unordered. The small dead zone tolerates the different
    # standardization of the index and tag columns; it is not a raw MAF cutoff.
    for direction in (-1.0, 1.0):
        hinge({
            "maf_target_index": direction,
            "maf_target_tag": -direction,
        }, -0.035, -6.0)

    # For minor frequencies p <= q, the largest achievable r^2 is
    # p*(1-q)/(q*(1-p)), allowing either LD phase. With m=(p+q)/2 and
    # d=q-p, r^2 >= .8 requires d <= (2/9)*m*(1-m) + d*d/18.
    #
    # The raw standardization constants are unavailable. Use the deliberately
    # approximate reference scale m = .25 + .14*z and d = .14*|z_i-z_t|.
    # Dropping the small quadratic-in-d term gives a concave tolerance curve.
    # Its tangent lines lie above it: they provide conservative, soft penalties
    # rather than pretending to be exact exclusions. Additional slack covers
    # differences between the two standardized columns and scale uncertainty.
    reference_mean = 0.25
    reference_sd = 0.14
    slack = 0.025
    constant = (2.0 / 9.0) * reference_mean * (1.0 - reference_mean) / reference_sd
    slope = (2.0 / 9.0) * (1.0 - 2.0 * reference_mean)
    curvature = (2.0 / 9.0) * reference_sd

    for anchor in (-1.25, -0.50, 0.50, 1.25):
        tangent_intercept = constant + curvature * anchor * anchor
        tangent_slope = slope - 2.0 * curvature * anchor
        for direction in (-1.0, 1.0):
            hinge({
                "maf_target_index": direction - 0.5 * tangent_slope,
                "maf_target_tag": -direction - 0.5 * tangent_slope,
            }, -(tangent_intercept + slack), -16.0)

    # Conditional on the observed source r^2, some source MAF mismatch can
    # explain imperfect r^2 even when D' is close to one. This is only a small,
    # capped correction: it cannot outweigh the target compatibility penalty.
    for direction in (-1.0, 1.0):
        terms = {
            "maf_source_index": direction,
            "maf_source_tag": -direction,
        }
        hinge(terms, -0.04, 0.80)
        hinge(terms, -0.45, -0.80)

    # Equal frequency shifts can preserve a shared haplotype. Unequal shifts
    # provide additional, weak evidence against that shared history, including
    # cases where folding to minor frequencies hides a change of LD phase.
    for direction in (-1.0, 1.0):
        hinge({
            "abs_af_shift_index": direction,
            "abs_af_shift_tag": -direction,
        }, -0.12, -0.65)

    # Unused inputs have exactly zero weights. Raw allele orientation and
    # transition status alone do not warrant an additional portability rule.
    positive = classes.index("ld_retained")
    negative = classes.index("ld_not_retained")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    W0[positive] = 0.5 * linear
    W0[negative] = -0.5 * linear
    b = np.zeros(2, dtype=np.float64)
    b[positive], b[negative] = -0.47, 0.47
    hidden_effect = np.asarray(effects, dtype=np.float64)
    W2 = np.zeros((2, len(effects)), dtype=np.float64)
    W2[positive] = 0.5 * hidden_effect
    W2[negative] = -0.5 * hidden_effect
    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(rows),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": W2,
    }
