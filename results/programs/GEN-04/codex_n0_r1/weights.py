import numpy as np


def build(features, classes):
    """Hand-specified approximation to log target-study association power.

    All scales and knots are fixed scientific heuristics. There is no fitting,
    file access, randomness, or dependence on any observations in this function.
    """
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("replicated")
    negative = classes.index("not_replicated")
    if len(features) != 18 or len(classes) != 2:
        raise ValueError("Expected the task's 18 features and two classes")

    linear = np.zeros(len(features), dtype=np.float64)
    intercept = float(np.log(7.0 / 6847.0))
    hidden_rows, hidden_biases, hidden_outputs = [], [], []

    def hinge(name, knot, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = 1.0
        hidden_rows.append(row)
        hidden_biases.append(-float(knot))
        hidden_outputs.append(float(coefficient))

    def spline(name, knots, values, weight, flat_left=True, flat_right=True):
        """Encode a fixed linear spline, centered to have value zero at x=0."""
        nonlocal intercept
        knots = np.asarray(knots, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        slopes = np.diff(values) / np.diff(knots)
        left = 0.0 if flat_left else slopes[0]
        right = 0.0 if flat_right else slopes[-1]
        linear[idx[name]] += weight * left
        intercept += weight * (values[0] - left * knots[0])
        previous = left
        for knot, following in zip(knots, list(slopes) + [right]):
            delta = weight * (following - previous)
            if abs(delta) > 1e-14:
                hinge(name, knot, delta)
            previous = following

        # All splines used here bracket zero.
        intercept -= weight * float(np.interp(0.0, knots, values))

    # A genome-wide significant Z starts around 5.45. The supplied standardized
    # quantiles suggest a central Z around 7--8 and a scale of a few Z units.
    # Subtracting 0.5 is a modest fixed winner's-curse allowance. Log Z makes
    # frequency and sample-size corrections additive, as in the power formula.
    strength_knots = [-0.70, -0.35, 0.0, 0.75, 1.5, 3.0,
                      5.0, 8.0, 12.0, 20.0, 35.0, 60.0, 100.0]
    strength_values = np.log(7.2 + 3.2 * np.asarray(strength_knots))
    spline("abs_z_discovery", strength_knots, strength_values, 1.0,
           flat_right=False)

    # Approximate MAF using the supplied standardized 1st/99th percentiles.
    # Map them conservatively to 0.005/0.495, not to zero and one half exactly.
    # Unknown normalization prevents precise reconstruction of very rare MAFs;
    # flat tails prevent spurious, unbounded inverse-frequency bonuses.
    maf_knots = np.array([0.005, 0.01, 0.02, 0.04, 0.08,
                          0.15, 0.25, 0.35, 0.5])
    log_heterozygosity = np.log(2.0 * maf_knots * (1.0 - maf_knots))
    for name, low, high, weight in (
        ("maf_target_marginal", -1.13, 2.00, 0.40),
        ("maf_discovery", -1.18, 2.01, -0.40),
    ):
        raw_scale = 0.49 / (high - low)
        raw_mean = 0.005 - low * raw_scale
        standardized_knots = (maf_knots - raw_mean) / raw_scale
        # The theoretical coefficient is +/-0.5. Use +/-0.4 to acknowledge
        # uncertainty in both frequency reconstruction and effect portability.
        spline(name, standardized_knots, log_heterozygosity, weight)

    # For quantitative traits in the same biobank, ancestry sample-size ratios
    # should vary considerably less than the discovery Z values. This assumes
    # an approximate natural-log-ratio SD of 0.12: half of it enters log Z.
    # Absolute target N would count the same information a second time.
    linear[idx["log_effective_n_ratio"]] = 0.06

    # Small, bounded portability priors. European-only dense LD can make a
    # sentinel more dependent on ancestry-specific tagging. Neighbouring
    # significant rows provide weak corroboration beyond the lead itself.
    # These terms are deliberately much weaker than association power.
    spline("abs_af_difference", [0.0, 4.0], [0.0, 4.0], -0.025)
    spline("ld_tag_count_r2_80", [0.0, 4.0], [0.0, 4.0], -0.015)
    spline("ld_score_sum_r2", [0.0, 4.0], [0.0, 4.0], -0.015)
    spline("n_significant_within_1mb", [0.0, 6.0], [0.0, 6.0], 0.012)

    # Symmetric logits make their difference exactly the constructed score.
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    w1 = np.asarray(hidden_rows, dtype=np.float64)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    w2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    for row, sign in ((positive, 0.5), (negative, -0.5)):
        w0[row] = sign * linear
        bias[row] = sign * intercept
        w2[row] = sign * np.asarray(hidden_outputs)
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
