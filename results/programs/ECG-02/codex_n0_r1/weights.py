import numpy as np


def build(features, classes):
    """Construct a deterministic, hand-written AF score; no data or fitting.

    Each ramp is a capped affine rule represented exactly by two ReLUs.
    Thresholds use the physical feature units in TASK.md. The score is
    heuristic evidence for AF, not a probability.
    """
    idx = {name: i for i, name in enumerate(features)}
    af = classes.index("atrial_fibrillation")
    other = classes.index("other_rhythm")
    if len(features) != 14 or len(idx) != 14 or len(classes) != 2 or af == other:
        raise ValueError("Expected the 14 distinct ECG features and two rhythm classes")

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    b[af] = -3.8
    hidden_rows = []
    hidden_biases = []
    output_weights = []

    def ramp(coefficients, lower, upper, strength):
        """Add strength * clip((coefficients @ x - lower)/(upper-lower), 0, 1)."""
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient / (upper - lower)
        hidden_rows.extend((row.copy(), row.copy()))
        hidden_biases.extend((-lower / (upper - lower), -upper / (upper - lower)))
        output_weights.extend((strength, -strength))

    # AF usually produces substantial, persistent interval irregularity.
    # Bound the rewards so missed beats cannot dominate through a huge SD.
    ramp({"rr_cv": 1.0}, 0.045, 0.230, 1.05)
    ramp({"rmssd_norm": 1.0}, 0.055, 0.320, 1.10)

    # MAD requires variability across many beats. Subtracting a fraction of
    # the median RR makes the onset approximately relative to heart rate,
    # without giving heart rate itself a positive AF coefficient.
    ramp({"rr_mad_ms": 1.0, "rr_median_ms": -0.030}, 0.0, 65.0, 1.90)
    ramp({"pnn50": 1.0}, 0.12, 0.78, 2.15)
    ramp({"pnn20": 1.0}, 0.30, 0.90, 0.85)
    ramp({"rr_entropy_bits": 1.0}, 1.20, 3.00, 0.85)

    # A few populated 50-ms bins suggest a regular or discrete-block rhythm.
    # Histogram entropy is evidence for dispersion, not temporal randomness.
    ramp({"rr_entropy_bits": -1.0}, -1.80, -0.80, -1.60)

    # Large SD with little median deviation suggests isolated ectopy, missed
    # detections, or pauses rather than diffuse irregularity. Allow skew and
    # a heart-rate-scaled tolerance before applying this bounded penalty.
    ramp(
        {"rr_sd_ms": 1.0, "rr_mad_ms": -2.60, "rr_mean_ms": -0.020},
        0.0, 120.0, -1.60,
    )

    # For independent intervals RMSSD is about sqrt(2)*SD; nearly alternating
    # intervals approach 2*SD. Penalize the latter, with a noise tolerance.
    ramp(
        {"rmssd_ms": 1.0, "rr_sd_ms": -1.65, "rr_mean_ms": -0.010},
        0.0, 65.0, -1.70,
    )

    # Smooth respiratory variation or a rate trend can have a large SD while
    # successive intervals remain similar. This is weak contrary evidence.
    ramp(
        {"rr_sd_ms": 1.0, "rmssd_ms": -1.0, "rr_mean_ms": -0.015},
        0.0, 90.0, -1.00,
    )

    # Uncorrelated continuous intervals have expected turning-point ratio
    # 2/3. Use a broad neutral region for finite 30-second samples.
    ramp({"rr_tpr": -1.0}, -0.52, -0.24, -1.45)
    ramp({"rr_tpr": 1.0}, 0.80, 0.98, -2.00)

    # Weakly repeatable pre-beat signal supports AF only modestly: absent P
    # waves also occur in flutter, junctional rhythms, and noisy recordings.
    ramp({"p_corr_mean": -1.0}, -0.40, 0.00, 0.30)

    # Repeatable pre-beat morphology supports an organized atrial rhythm.
    # At fast rates raise the correlation threshold, since the sampled
    # region can overlap the preceding T wave. At RR=750 ms it is 0.40.
    ramp(
        {"p_corr_mean": 1.0, "rr_median_ms": 0.0004},
        0.70, 1.20, -1.25,
    )

    # Amplitude only modestly reinforces waveform coherence. Its entire
    # contribution is bounded because the ECG amplitude is uncalibrated.
    ramp(
        {"p_corr_mean": 1.0, "p_avg_ptp_mv": 2.0},
        0.75, 1.20, -0.45,
    )

    # With fewer than five beats the remaining features are median-imputed.
    # Move that otherwise moderately positive score toward the uncertain
    # middle, rather than treating imputed variability as observed evidence.
    ramp({"n_beats": -1.0}, -5.0, -4.0, -0.60)

    # Small residual slopes preserve ranking after the main ramps saturate.
    # They use bounded shares/correlation and slowly varying entropy, never
    # raw RR magnitudes or an independent tachycardia prior.
    W0[af, idx["pnn50"]] = 0.15
    W0[af, idx["rr_entropy_bits"]] = 0.04
    W0[af, idx["p_corr_mean"]] = -0.10

    W1 = np.asarray(hidden_rows, dtype=np.float64)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    W2[af] = np.asarray(output_weights, dtype=np.float64)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
