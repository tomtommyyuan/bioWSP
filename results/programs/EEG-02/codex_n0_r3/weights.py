import numpy as np


# Rules: (name, linear projection, onset, width, score weight).
# Each contributes weight * clip(projection(x) - onset, 0, width).
# Every constant is hand chosen. A 6 dB increase corresponds to approximately
# twice the amplitude (or four times the power); 12 dB is fourfold amplitude.
RULES = (
    # Means emphasize spatial support; maxima retain weaker focal evidence.
    ("line_length_mean", {"line_length_mean_rel_db": 1.0}, 1.0, 16.0, 0.30),
    ("line_length_max", {"line_length_max_rel_db": 1.0}, 2.0, 20.0, 0.12),
    ("rms_mean", {"rms_mean_rel_db": 1.0}, 2.0, 12.0, 0.06),
    ("rms_max", {"rms_max_rel_db": 1.0}, 3.0, 15.0, 0.025),
    ("theta_mean", {"theta_mean_rel_db": 1.0}, 1.5, 16.5, 0.11),
    ("theta_max", {"theta_max_rel_db": 1.0}, 2.5, 20.5, 0.045),
    ("alpha_mean", {"alpha_mean_rel_db": 1.0}, 2.0, 16.0, 0.11),
    ("alpha_max", {"alpha_max_rel_db": 1.0}, 3.0, 20.0, 0.045),
    ("beta_mean", {"beta_mean_rel_db": 1.0}, 2.5, 17.5, 0.12),
    ("beta_max", {"beta_max_rel_db": 1.0}, 3.5, 21.5, 0.05),

    # Joint support for increased activity and a simpler, more rhythmic signal.
    # Center complexity/entropy at plausible rhythmic EEG levels, then require
    # additional activation. These are bounded soft preferences, not hard gates.
    (
        "rhythmic_mean",
        {
            "line_length_mean_rel_db": 0.55,
            "theta_mean_rel_db": 0.25,
            "alpha_mean_rel_db": 0.20,
            "complexity_mean": -2.5,
            "entropy_mean": -12.0,
        },
        4.5 - 2.5 * 2.5 - 12.0 * 0.65,
        9.0,
        0.24,
    ),
    (
        "rhythmic_focal",
        {
            "line_length_max_rel_db": 0.45,
            "theta_max_rel_db": 0.35,
            "alpha_max_rel_db": 0.20,
            "complexity_min": -2.0,
            "entropy_min": -9.0,
        },
        5.5 - 2.0 * 1.7 - 9.0 * 0.48,
        11.0,
        0.13,
    ),
    (
        "rhythmic_fast",
        {
            "beta_mean_rel_db": 0.45,
            "beta_max_rel_db": 0.20,
            "alpha_mean_rel_db": 0.20,
            "line_length_mean_rel_db": 0.15,
            "complexity_mean": -2.0,
            "entropy_mean": -12.0,
        },
        5.0 - 2.0 * 2.0 - 12.0 * 0.65,
        10.0,
        0.10,
    ),

    # Gamma-dominated spectra often indicate muscle. Absolute band contrasts
    # avoid penalizing a relative gamma rise from a tiny baseline by itself.
    # Gamma and beta have similar bandwidths; theta and alpha are narrower,
    # hence the more permissive 6 dB onset for the second contrast.
    (
        "gamma_over_beta_mean",
        {"gamma_mean_db": 1.0, "beta_mean_db": -1.0},
        -2.0,
        18.0,
        -0.18,
    ),
    (
        "gamma_over_theta_alpha",
        {"gamma_mean_db": 1.0, "theta_mean_db": -0.5, "alpha_mean_db": -0.5},
        6.0,
        20.0,
        -0.14,
    ),
    (
        "gamma_over_beta_max",
        {"gamma_max_db": 1.0, "beta_max_db": -1.0},
        0.0,
        20.0,
        -0.08,
    ),
    (
        "fast_irregular_activity",
        {"mobility_mean_hz": 0.25, "mobility_min_hz": 0.15, "entropy_mean": 12.0},
        0.25 * 16.0 + 0.15 * 10.0 + 12.0 * 0.75,
        8.0,
        -0.65,
    ),
    ("very_high_entropy", {"entropy_mean": 1.0}, 0.80, 0.16, -10.0),

    # Sleep, eye movements, and postictal slowing make isolated delta activity
    # weak evidence. Keep penalties modest: seizures can also contain delta.
    (
        "delta_selective_rise",
        {
            "delta_mean_rel_db": 1.0,
            "theta_mean_rel_db": -0.5,
            "alpha_mean_rel_db": -0.3,
            "beta_mean_rel_db": -0.2,
        },
        4.0,
        14.0,
        -0.14,
    ),
    (
        "delta_dominated_spectrum",
        {
            "delta_mean_db": 1.0,
            "theta_mean_db": -0.6,
            "alpha_mean_db": -0.25,
            "beta_mean_db": -0.15,
        },
        14.0,
        16.0,
        -0.09,
    ),
    ("very_slow_activity", {"mobility_mean_hz": -1.0}, -3.0, 3.0, -0.40),

    # Extreme spatial disparities suggest electrode artefacts. Wide allowances
    # preserve ordinary channel differences and moderately focal events.
    (
        "line_length_channel_outlier",
        {"line_length_max_db": 1.0, "line_length_mean_db": -1.0},
        14.0,
        18.0,
        -0.16,
    ),
    (
        "rms_channel_outlier",
        {"rms_max_db": 1.0, "rms_mean_db": -1.0},
        18.0,
        18.0,
        -0.07,
    ),

    # Small, bounded amplitude checks: under about 4 uV mean RMS, over about
    # 400 uV mean RMS, or over 1000 uV maximum RMS.
    ("very_low_amplitude", {"rms_mean_db": -1.0}, -12.0, 20.0, -0.12),
    ("very_high_mean_amplitude", {"rms_mean_db": 1.0}, 52.0, 20.0, -0.12),
    ("very_high_max_amplitude", {"rms_max_db": 1.0}, 60.0, 20.0, -0.07),
)

SCORE_BIAS = -7.0


def build(features, classes):
    """Compile fixed physiological rules into a 52-unit NumPy ReLU model.

    The non_ictal logit is zero; the ictal logit is a ranking score, not a
    calibrated log probability. Feature and class positions are resolved by
    name. This function performs no I/O and uses no learned quantities.
    """
    if len(features) != 37 or len(set(features)) != 37:
        raise ValueError("Expected 37 distinct feature names")
    if len(classes) != 2 or set(classes) != {"non_ictal", "ictal"}:
        raise ValueError("Expected the non_ictal and ictal classes")

    idx = {name: i for i, name in enumerate(features)}
    ictal = list(classes).index("ictal")
    hidden = 2 * len(RULES)
    if not 1 <= hidden <= 64:
        raise ValueError("Hidden-layer size is outside the task's limits")

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((2, hidden), dtype=np.float64)
    b[ictal] = SCORE_BIAS

    # clip(z - t, 0, c) = relu(z - t) - relu(z - t - c).
    # Paired units bound rewards and penalties without another layer.
    for rule_index, (_, terms, onset, width, gain) in enumerate(RULES):
        row = 2 * rule_index
        for name, coefficient in terms.items():
            W1[row:row + 2, idx[name]] = coefficient
        b1[row] = -onset
        b1[row + 1] = -(onset + width)
        W2[ictal, row] = gain
        W2[ictal, row + 1] = -gain

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
