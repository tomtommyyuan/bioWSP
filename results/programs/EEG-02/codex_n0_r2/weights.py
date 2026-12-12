import numpy as np


def build(features, classes):
    """Construct a fixed, hand-designed EEG score; no data or fitted parameters.

    Each rule is compiled into affine terms and at most two ReLU units.
    The non_ictal logit is zero; the ictal logit is the complete score.
    All dB differences below compare quantities with compatible units.
    """
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 37 or len(idx) != 37:
        raise ValueError("Expected 37 distinct EEG features")
    if len(classes) != 2 or set(classes) != {"non_ictal", "ictal"}:
        raise ValueError("Expected non_ictal and ictal classes")
    ictal = classes.index("ictal")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    # A heuristic flagging threshold, not calibrated log odds. Ranking does
    # not depend on this constant, and no threshold feedback is available.
    bias[ictal] = -5.0
    hidden_rows, hidden_biases, output_weights = [], [], []

    def vector(terms):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] += coefficient
        return row

    def hinge(terms, offset, coefficient):
        """Add coefficient * max(terms @ x + offset, 0)."""
        hidden_rows.append(vector(terms))
        hidden_biases.append(float(offset))
        output_weights.append(float(coefficient))

    def ramp(terms, lower, upper, coefficient):
        """Add coefficient * clip(terms @ x - lower, 0, upper-lower)."""
        hinge(terms, -lower, coefficient)
        hinge(terms, -upper, -coefficient)

    def minimum(left, left_offset, right, right_offset):
        """Add min(left @ x + left_offset, right @ x + right_offset)."""
        left_row, right_row = vector(left), vector(right)
        w0[ictal] += right_row
        bias[ictal] += right_offset
        # min(a, r) = r - relu(r - a), exactly, with one hidden layer.
        hidden_rows.append(right_row - left_row)
        hidden_biases.append(float(right_offset - left_offset))
        output_weights.append(-1.0)

    # Sustained ictal activity commonly raises amplitude and line length,
    # with excess power in one or more of the theta, alpha and beta bands.
    # Ignore small fluctuations. Cap large changes so a single extreme
    # measurement cannot dominate the score. Mean features receive more
    # weight; maxima supply complementary evidence for focal activity.
    support = (
        ("line_length_mean_rel_db", 2.0, 14.0, 0.240),
        ("line_length_max_rel_db", 3.0, 18.0, 0.100),
        ("rms_mean_rel_db", 2.0, 12.0, 0.070),
        ("rms_max_rel_db", 3.0, 16.0, 0.025),
        ("theta_mean_rel_db", 2.0, 14.0, 0.130),
        ("theta_max_rel_db", 3.0, 18.0, 0.065),
        ("alpha_mean_rel_db", 2.0, 15.0, 0.105),
        ("alpha_max_rel_db", 3.0, 19.0, 0.055),
        ("beta_mean_rel_db", 3.0, 17.0, 0.075),
        ("beta_max_rel_db", 4.0, 20.0, 0.035),
    )
    for feature, lower, upper, coefficient in support:
        ramp({feature: 1.0}, lower, upper, coefficient)

    # Band power in dB and RMS in 20*log10 units both change by 20*log10(g)
    # under an amplitude gain g. Their relative difference therefore adds
    # evidence for spectral redistribution, beyond a broadband gain.
    for band, lower, coefficient in (
        ("theta", 2.0, 0.080),
        ("alpha", 3.0, 0.070),
        ("beta", 4.0, 0.045),
    ):
        ramp(
            {band + "_mean_rel_db": 1.0, "rms_mean_rel_db": -1.0},
            lower, lower + 10.0, coefficient,
        )

    # Rhythmicity helps only as far as activity above the file baseline
    # supports it. These exact minima also penalize markedly irregular or
    # suppressed windows. Channel minima can reflect a focal rhythm; the
    # summaries do not establish that the same channel has high amplitude.
    minimum(
        {"line_length_mean_rel_db": 0.12, "line_length_max_rel_db": 0.06},
        -0.36,
        {"entropy_mean": -4.0}, 4.0 * 0.78,
    )
    minimum(
        {"line_length_mean_rel_db": 0.06, "line_length_max_rel_db": 0.04},
        -0.20,
        {"complexity_mean": -0.40}, 0.40 * 3.20,
    )
    minimum(
        {"line_length_max_rel_db": 0.07}, -0.21,
        {"entropy_min": -1.20}, 1.20 * 0.58,
    )

    # High-frequency, spectrally broad activity is often muscle/electrical
    # artifact. Use several modest penalties rather than a hard exclusion:
    # genuine seizures can include fast activity and irregular waveforms.
    hinge({"gamma_mean_db": 1.0, "beta_mean_db": -1.0}, 4.0, -0.150)
    hinge({"gamma_max_db": 1.0, "beta_max_db": -1.0}, 2.0, -0.060)
    hinge(
        {"gamma_mean_rel_db": 1.0, "alpha_mean_rel_db": -0.5,
         "beta_mean_rel_db": -0.5}, -6.0, -0.075,
    )
    hinge(
        {"gamma_max_rel_db": 1.0, "alpha_max_rel_db": -0.5,
         "beta_max_rel_db": -0.5}, -9.0, -0.025,
    )
    hinge({"mobility_mean_hz": 1.0}, -18.0, -0.130)
    hinge({"mobility_min_hz": 1.0}, -14.0, -0.080)
    hinge({"entropy_mean": 1.0}, -0.83, -3.0)

    # Slow sleep activity and large slow transients can raise amplitude
    # without an evolving ictal rhythm. Slow seizures remain possible, so
    # these penalties are mild and delta is never a hard rejection rule.
    hinge({"mobility_mean_hz": -1.0}, 3.0, -0.250)
    hinge({"delta_mean_db": 1.0, "theta_mean_db": -1.0}, -10.0, -0.055)
    hinge(
        {"delta_mean_rel_db": 1.0, "theta_mean_rel_db": -1.0},
        -5.0, -0.060,
    )
    hinge({"complexity_mean": 1.0}, -4.5, -0.120)
    hinge({"complexity_max": 1.0}, -8.0, -0.025)

    # Very large amplitudes or exceptionally isolated channel excursions
    # are suspicious. The generous thresholds preserve ordinary focal and
    # high-amplitude seizures. Absolute floors suppress empty recordings.
    hinge({"rms_mean_db": 1.0}, -54.0, -0.100)
    hinge({"rms_max_db": 1.0}, -62.0, -0.050)
    hinge({"rms_mean_rel_db": 1.0}, -18.0, -0.100)
    hinge({"rms_max_rel_db": 1.0}, -26.0, -0.050)
    hinge(
        {"line_length_max_db": 1.0, "line_length_mean_db": -1.0},
        -16.0, -0.060,
    )
    hinge({"rms_max_db": 1.0, "rms_mean_db": -1.0}, -18.0, -0.050)
    hinge({"rms_mean_db": -1.0}, 10.0, -0.120)
    hinge({"line_length_mean_db": -1.0}, 45.0, -0.080)

    w1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    w2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    w2[ictal] = np.asarray(output_weights, dtype=np.float64)
    assert len(hidden_rows) == 49
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
