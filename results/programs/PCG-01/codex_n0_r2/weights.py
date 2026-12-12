import numpy as np


def build(features, classes):
    """Compile a fixed acoustic heuristic into a 64-unit ReLU model.

    All coefficients are hand chosen. The medians and recorded-mask values
    below are the rounded, standardized reference values printed in TASK.md.
    This function performs no fitting, file access, or random operations.
    """
    idx = {name: i for i, name in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    if len(features) != 40 or len(idx) != 40:
        raise ValueError("Expected 40 distinct heart-sound features")
    if len(classes) != 2 or set(classes) != {"murmur_absent", "murmur_present"}:
        raise ValueError("Expected the two murmur classes")

    sites = ("AV", "PV", "TV", "MV")
    recorded_values = (0.40, 0.43, 0.48, 0.28)
    autocorrelation_medians = (-0.20, -0.22, -0.21, -0.22)

    # summary, signed evidence weight, lower/upper limits after median
    # centering, and the four published medians in AV/PV/TV/MV order.
    # Mid-frequency power is the main evidence; brightness and entropy
    # receive small weights because recording noise can also increase them.
    specifications = (
        ("envelope_coefficient_of_variation", -0.28, -1.3, 2.5,
         (-0.24, -0.18, -0.19, -0.19)),
        ("power_fraction_120_200_hz", 0.28, -1.6, 2.5,
         (-0.14, -0.19, -0.19, -0.14)),
        ("power_fraction_200_400_hz", 0.48, -1.2, 3.0,
         (-0.18, -0.20, -0.16, -0.19)),
        ("power_fraction_20_60_hz", -0.20, -1.4, 2.5,
         (-0.24, -0.16, -0.15, -0.27)),
        ("power_fraction_400_800_hz", 0.10, -1.0, 2.0,
         (-0.22, -0.27, -0.31, -0.17)),
        ("spectral_entropy_20_800_hz", 0.10, -2.5, 1.3,
         (0.21, 0.18, 0.13, 0.29)),
        ("zero_crossings_per_second", 0.10, -1.8, 2.0,
         (-0.04, -0.09, -0.11, -0.01)),
    )

    linear = np.zeros(len(features), dtype=np.float64)
    intercept = -1.2  # Approximate prevalence intercept; irrelevant to ranking.
    hidden_rows, hidden_biases, output_weights = [], [], []

    def add_hinge(row, bias, coefficient):
        hidden_rows.append(row.copy())
        hidden_biases.append(float(bias))
        output_weights.append(float(coefficient))

    for site_number, site in enumerate(sites):
        local_row = np.zeros(len(features), dtype=np.float64)
        local_bias = 0.0
        for summary, weight, lower, upper, medians in specifications:
            column = idx[site + "__" + summary]
            median = medians[site_number]
            coefficient = 0.20 * weight

            # clip(t, lower, upper) = t + relu(lower-t) - relu(t-upper).
            # This bounded, additive term accumulates evidence across sites.
            linear[column] += coefficient
            intercept -= coefficient * median
            row = np.zeros(len(features), dtype=np.float64)
            row[column] = -1.0
            add_hinge(row, median + lower, coefficient)
            row[column] = 1.0
            add_hinge(row, -median - upper, -coefficient)

            local_row[column] = weight
            local_bias -= weight * median

        # Regular repetition supplies only weak supporting evidence, and only
        # through this joint acoustic score. The ambiguous 60-120 Hz band is
        # intentionally unused because it contains both heart sounds/murmurs.
        ac_column = idx[site + "__envelope_autocorrelation_0p25_1p5_s"]
        local_row[ac_column] = 0.06
        local_bias -= 0.06 * autocorrelation_medians[site_number]

        # The mask is a z-score: neutral at its recorded value, strongly
        # suppressive at its negative absent value. It has no direct weight.
        mask_column = idx[site + "__recorded_mask"]
        local_row[mask_column] = 2.0
        local_bias -= 2.0 * recorded_values[site_number]

        # A localized murmur need not be audible at every valve. Add a bonus
        # for positive joint evidence at any site, capped to limit outliers.
        # The joint score uses raw centered features (one hidden layer),
        # whereas the additive component above clips each feature separately.
        threshold, cap, strength = 0.45, 2.4, 0.45
        add_hinge(local_row, local_bias - threshold, strength)
        add_hinge(local_row, local_bias - threshold - cap, -strength)

    hidden = np.asarray(hidden_rows, dtype=np.float64)
    hidden_bias = np.asarray(hidden_biases, dtype=np.float64)
    hidden_output = np.asarray(output_weights, dtype=np.float64)
    assert hidden.shape == (64, 40)

    # Symmetric logits preserve the hand-designed score as their difference.
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    w2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    for label, sign in (("murmur_absent", -0.5), ("murmur_present", 0.5)):
        row = class_idx[label]
        w0[row] = sign * linear
        bias[row] = sign * intercept
        w2[row] = sign * hidden_output
    return {"W0": w0, "b": bias, "W1": hidden, "b1": hidden_bias, "W2": w2}
