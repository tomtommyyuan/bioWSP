"""Hand-specified LD-transfer ranking model; no training or data access."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    negative = classes.index("ld_not_retained")
    positive = classes.index("ld_retained")
    n = len(features)

    def vector(terms):
        result = np.zeros(n, dtype=np.float64)
        for name, value in terms.items():
            result[idx[name]] = value
        return result

    linear = vector({
        "source_r2": 0.95,
        "log1p_distance_bp": -0.80,
        "abs_af_shift_index": -0.06,
        "abs_af_shift_tag": -0.06,
    })
    rows, biases, effects = [], [], []

    def hinge(row, bias, effect):
        rows.append(row)
        biases.append(bias)
        effects.append(effect)

    # Approximate frequency coordinates, anchored to the supplied 1st/99th
    # percentiles. These are biological heuristics, not recovered scaler values.
    # The same frequency anchors apply to both members of the unordered pair.
    low_frequency, high_frequency = 0.015, 0.495
    scale_index = (high_frequency - low_frequency) / (1.67 + 1.67)
    scale_tag = (high_frequency - low_frequency) / (1.68 + 1.71)
    mean_index = low_frequency + 1.67 * scale_index
    mean_tag = low_frequency + 1.68 * scale_tag
    scale = 0.5 * (scale_index + scale_tag)

    difference = vector({
        "maf_target_index": scale_index / scale,
        "maf_target_tag": -scale_tag / scale,
    })
    difference_bias = (mean_index - mean_tag) / scale
    midpoint = vector({
        "maf_target_index": 0.5 * scale_index,
        "maf_target_tag": 0.5 * scale_tag,
    })
    midpoint_bias = 0.5 * (mean_index + mean_tag)

    # Prefer close minor-allele frequencies even within the feasible region.
    for sign in (-1.0, 1.0):
        hinge(sign * difference, sign * difference_bias, -1.50)

    # For minor frequencies p <= q, the largest possible r^2 in either phase
    # is p(1-q) / [q(1-p)]. Writing m=(p+q)/2 and d=q-p, r^2 >= rho
    # requires approximately d <= 2(1-rho)/(1+rho) * m(1-m).
    # Tangents to this concave tolerance give three linear, frequency-dependent
    # mismatch tests that fit into a single ReLU layer. Small slack acknowledges
    # that the true feature means and scales were not supplied.
    rho = 0.80
    tolerance_factor = 2.0 * (1.0 - rho) / (1.0 + rho)
    slack = 0.025
    for anchor in (0.10, 0.25, 0.40):
        slope = tolerance_factor * (1.0 - 2.0 * anchor) / scale
        intercept = tolerance_factor * anchor * anchor / scale
        tolerance_row = slope * midpoint
        tolerance_bias = intercept + slope * midpoint_bias + slack
        for sign in (-1.0, 1.0):
            row = sign * difference - tolerance_row
            bias = sign * difference_bias - tolerance_bias
            # A steep initial penalty becomes gentler beyond the boundary:
            # -4 ReLU(v) - 6 min(ReLU(v), 0.18).
            hinge(row, bias, -10.0)
            hinge(row, bias - 0.18, 6.0)

    # Nearly perfect European LD is more convincing than merely passing the
    # source threshold. Very short separation also supports shared haplotypes.
    source = vector({"source_r2": 1.0})
    hinge(source, -0.55, 0.80)
    hinge(source, -1.10, 1.40)
    hinge(vector({"log1p_distance_bp": -1.0}), -1.0, 0.25)

    # Shared haplotypes can change frequency substantially between populations.
    # Unequal shifts are more concerning than a large shared shift. Align the
    # two standardized shift coordinates approximately using the stated ranges.
    shift_scale_index = 4.275 / (1.22 + 3.09)
    shift_scale_tag = 4.275 / (1.24 + 3.00)
    shift_difference = vector({
        "abs_af_shift_index": shift_scale_index,
        "abs_af_shift_tag": -shift_scale_tag,
    })
    shift_bias = 1.22 * shift_scale_index - 1.24 * shift_scale_tag
    for sign in (-1.0, 1.0):
        hinge(sign * shift_difference, sign * shift_bias, -0.50)

    # A weak phase-consistency check: when the European alternate frequencies
    # are almost equal, a large African alternate-frequency gap is suspicious.
    # The source term relaxes this check for complementary-frequency tag pairs.
    hinge(vector({
        "abs_af_difference_target": 1.0,
        "abs_af_difference_source": -2.50,
    }), -0.49, -1.10)

    # Allele identity and transition status receive no independent weight.
    # Split the score symmetrically between the two class logits.
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W1 = np.stack(rows)
    b1 = np.asarray(biases, dtype=np.float64)
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W0[positive], W0[negative] = 0.5 * linear, -0.5 * linear
    b[positive], b[negative] = -0.47, 0.47
    W2[positive] = 0.5 * np.asarray(effects, dtype=np.float64)
    W2[negative] = -W2[positive]
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
