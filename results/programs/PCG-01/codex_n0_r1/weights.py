"""Hand-specified murmur evidence; no training or data access."""

import numpy as np


SUMMARIES = (
    "envelope_autocorrelation_0p25_1p5_s",
    "envelope_coefficient_of_variation",
    "power_fraction_120_200_hz",
    "power_fraction_200_400_hz",
    "power_fraction_20_60_hz",
    "power_fraction_400_800_hz",
    "power_fraction_60_120_hz",
    "spectral_entropy_20_800_hz",
    "zero_crossings_per_second",
)

# These are the rounded standardized medians and mask values supplied in TASK.md.
SITE_INFO = {
    "AV": (0.40, -2.49, (-0.20, -0.24, -0.14, -0.18, -0.24, -0.22, -0.11, 0.21, -0.04)),
    "PV": (0.43, -2.31, (-0.22, -0.18, -0.19, -0.20, -0.16, -0.27, -0.07, 0.18, -0.09)),
    "TV": (0.48, -2.07, (-0.21, -0.19, -0.19, -0.16, -0.15, -0.31, -0.04, 0.13, -0.11)),
    "MV": (0.28, -3.56, (-0.22, -0.19, -0.14, -0.19, -0.27, -0.17, -0.09, 0.29, -0.01)),
}

# Turbulence shifts energy above the low-frequency heart sounds. The uppermost
# band, entropy, and zero crossings get modest weights because noise raises them.
SPECTRAL = np.array([0.00, 0.00, 0.45, 0.80, -0.35, 0.20, -0.05, 0.08, 0.12])
MURMUR = np.array([0.10, -0.35, 0.45, 0.80, -0.35, 0.20, -0.05, 0.08, 0.12])
BURST = np.array([-0.10, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00])
HIGH_FREQUENCY_NOISE = np.array([-0.20, 0.00, -0.30, -0.65, 0.00, 0.70, 0.00, 0.15, 0.30])


def build(features, classes):
    """Return a deterministic, name-indexed, 44-unit ReLU scoring model."""
    features = list(features)
    classes = list(classes)
    if len(features) != 40 or len(set(features)) != 40:
        raise ValueError("Expected 40 distinct heart-sound features")
    if len(classes) != 2 or set(classes) != {"murmur_absent", "murmur_present"}:
        raise ValueError("Expected murmur_absent and murmur_present classes")
    idx = {name: i for i, name in enumerate(features)}
    present = classes.index("murmur_present")
    rows, biases, gains = [], [], []

    for site, (recorded, missing, median_values) in SITE_INFO.items():
        signal_idx = [idx[site + "__" + summary] for summary in SUMMARIES]
        mask_idx = idx[site + "__recorded_mask"]
        medians = np.asarray(median_values, dtype=np.float64)
        # Approximately zero for recorded sites, -8 for missing sites. Missing
        # summaries are median-imputed, so every associated hinge is inactive.
        gate_slope = 8.0 / (recorded - missing)
        gate_bias = -gate_slope * recorded

        def hinge(coefficients, threshold, gain, centered=True):
            row = np.zeros(len(features), dtype=np.float64)
            row[signal_idx] = coefficients
            row[mask_idx] = gate_slope
            offset = float(np.dot(coefficients, medians)) if centered else 0.0
            rows.append(row)
            biases.append(gate_bias - threshold - offset)
            gains.append(gain)

        def bounded(coefficients, lower, upper, gain, centered=True):
            # gain * clip(local_evidence + gate - lower, 0, upper - lower)
            hinge(coefficients, lower, gain, centered)
            hinge(coefficients, upper, -gain, centered)

        # Mild signed evidence across locations. The reference hinge makes a
        # median-valued location neutral, including with rounded mask values.
        bounded(MURMUR, -0.80, 2.00, 0.20)
        hinge(np.zeros(len(SUMMARIES)), -0.80, -0.20)

        # A focal murmur can be loud at just one valve. Give stronger positive
        # local evidence extra weight, with a cap to limit extreme recordings.
        bounded(MURMUR, 0.35, 2.85, 0.70)

        # Preserve some spectral evidence when the envelope remains peaked;
        # a murmur need not fill the complete cardiac cycle.
        bounded(SPECTRAL, 0.75, 2.75, 0.15)

        # Small, capped deductions for impulsive envelopes or disproportionately
        # high upper-band energy. Neither is a hard exclusion of a real murmur.
        bounded(BURST, 1.75, 3.75, -0.12, centered=False)
        bounded(HIGH_FREQUENCY_NOISE, 1.50, 3.50, -0.10)

    w1 = np.stack(rows)
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[present] = gains
    bias = np.zeros(len(classes), dtype=np.float64)
    # Only an intercept: the supplied visit prevalence cannot change ranking.
    bias[present] = np.log(123.0 / 409.0)
    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": bias,
        "W1": w1,
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": w2,
    }
