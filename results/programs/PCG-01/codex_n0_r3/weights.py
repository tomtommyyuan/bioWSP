import numpy as np


# All constants are hand chosen. Medians and mask endpoints are copied from
# TASK.md; they are not estimated by this module.
_SUMMARIES = (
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
_EVIDENCE = (0.10, -0.40, 0.45, 0.80, -0.30, 0.30, -0.05, 0.15, 0.20)
_LOCATIONS = {
    "AV": {
        "mask": (-2.49, 0.40),
        "median": (-0.20, -0.24, -0.14, -0.18, -0.24, -0.22, -0.11, 0.21, -0.04),
    },
    "PV": {
        "mask": (-2.31, 0.43),
        "median": (-0.22, -0.18, -0.19, -0.20, -0.16, -0.27, -0.07, 0.18, -0.09),
    },
    "TV": {
        "mask": (-2.07, 0.48),
        "median": (-0.21, -0.19, -0.19, -0.16, -0.15, -0.31, -0.04, 0.13, -0.11),
    },
    "MV": {
        "mask": (-3.56, 0.28),
        "median": (-0.22, -0.19, -0.14, -0.19, -0.27, -0.17, -0.09, 0.29, -0.01),
    },
}


def build(features, classes):
    """Construct a deterministic, hand-written murmur-evidence network.

    For a recorded location, let s be the weighted, median-centered summaries.
    Its contribution is

        0.35 * clip(s, -2, 4) + 0.65 * clip(s - 0.5, 0, 3).

    Four ReLUs implement this function. A standardized-mask shift switches the
    ReLUs off at an absent location, and a linear mask term removes the baseline
    only at a recorded location. Missing locations thus contribute zero at the
    published mask endpoints. Their rounding introduces only small errors.

    The returned logits encode -1.20 plus the sum of the site contributions.
    This is a ranking score, not a calibrated clinical probability.
    """
    idx = {name: i for i, name in enumerate(features)}
    expected = {
        f"{location}__{summary}"
        for location in _LOCATIONS
        for summary in ("recorded_mask",) + _SUMMARIES
    }
    if len(features) != 40 or set(idx) != expected:
        raise ValueError("Expected the 40 named heart-sound features from TASK.md")
    if len(classes) != 2 or set(classes) != {"murmur_absent", "murmur_present"}:
        raise ValueError("Expected murmur_absent and murmur_present")

    # Small negative evidence is retained; stronger local evidence gets a
    # steeper slope. Saturation limits the effect of extreme/noisy recordings.
    base_gain = 0.35
    focal_gain = 0.65
    lower, upper = -2.0, 4.0
    focal_start, focal_stop = 0.5, 3.5
    mask_shift = 2.0

    score_linear = np.zeros(len(features), dtype=np.float64)
    score_bias = -1.20  # Approximate prior log odds of the supplied 23% prevalence.
    hidden_rows, hidden_biases, output_weights = [], [], []

    for location, constants in _LOCATIONS.items():
        direction = np.zeros(len(features), dtype=np.float64)
        for summary, weight in zip(_SUMMARIES, _EVIDENCE):
            direction[idx[f"{location}__{summary}"]] = weight
        center = float(np.dot(_EVIDENCE, constants["median"]))
        mask_idx = idx[f"{location}__recorded_mask"]
        absent, recorded = constants["mask"]
        direction[mask_idx] = mask_shift
        origin = -center - mask_shift * recorded

        # q = s + 2 * (standardized_mask - recorded_endpoint).
        # At an absent, median-filled site q <= -5.1, below all four hinges.
        for threshold, coefficient in (
            (lower, base_gain),
            (upper, -base_gain),
            (focal_start, focal_gain),
            (focal_stop, -focal_gain),
        ):
            hidden_rows.append(direction.copy())
            hidden_biases.append(origin - threshold)
            output_weights.append(coefficient)

        # Add base_gain * lower * p, where p converts the two published
        # standardized mask endpoints to 0 (absent) and 1 (recorded).
        correction = base_gain * lower / (recorded - absent)
        score_linear[mask_idx] += correction
        score_bias -= correction * absent

    # Symmetric logits keep score = logits[present] - logits[absent].
    class_sign = np.array(
        [1.0 if name == "murmur_present" else -1.0 for name in classes],
        dtype=np.float64,
    )
    return {
        "W0": 0.5 * class_sign[:, None] * score_linear[None, :],
        "b": 0.5 * class_sign * score_bias,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": 0.5 * class_sign[:, None] * np.asarray(output_weights)[None, :],
    }
