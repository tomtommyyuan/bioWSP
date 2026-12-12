import numpy as np


def build(features, classes):
    """Construct a bounded, hand-written AF score; no data or fitting is used.

    Each pair of hidden units implements a clipped linear ramp of an affine
    measurement. Constants express physiological judgments, not estimates.
    The other-rhythm logit is zero, so the AF logit is also the score.
    """
    idx = {name: i for i, name in enumerate(features)}
    af = classes.index("atrial_fibrillation")
    classes.index("other_rhythm")
    hidden_rows, hidden_biases, output_weights = [], [], []

    def ramp(terms, low, high, weight, offset=0.0):
        """Add weight * clip((offset + terms @ x - low)/(high-low), 0, 1)."""
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient / (high - low)
        bias = (offset - low) / (high - low)
        hidden_rows.extend((row, row.copy()))
        hidden_biases.extend((bias, bias - 1.0))
        output_weights.extend((weight, -weight))

    # Distributed irregularity is the main evidence. Saturation prevents one
    # noisy measurement from overwhelming the rest of the window's evidence.
    ramp({"rr_cv": 1.0}, 0.035, 0.18, 2.00)
    ramp({"rr_cv": 1.0}, 0.18, 0.32, 0.45)
    ramp({"rmssd_norm": 1.0}, 0.045, 0.26, 1.25)
    ramp({"pnn50": 1.0}, 0.10, 0.70, 1.55)
    ramp({"pnn20": 1.0}, 0.30, 0.90, 0.40)
    ramp({"rr_entropy_bits": 1.0}, 1.10, 2.80, 1.40)
    ramp({"rr_entropy_bits": 1.0}, 2.80, 3.50, 0.35)

    # Robust spread must exceed a rate-dependent floor. This is an affine
    # margin, not an exact computation of MAD / mean RR.
    ramp({"rr_mad_ms": 1.0, "rr_mean_ms": -0.04}, 0.0, 55.0, 1.70)

    # Independent continuous RR intervals have a turning-point ratio of 2/3.
    # Use a broad tolerance: only a few dozen intervals occur in a window.
    ramp({"rr_tpr": -1.0}, 0.0, 0.22, -1.70, offset=0.58)
    ramp({"rr_tpr": 1.0}, 0.76, 0.93, -2.00)

    # For a roughly stationary interval sequence, RMSSD / SD is near sqrt(2)
    # without lag-one correlation. Smooth variation lowers it; alternation
    # raises it toward 2. These penalties require appreciable absolute spread.
    ramp({"rr_sd_ms": 1.10, "rmssd_ms": -1.0}, 0.0, 65.0, -1.25)
    ramp({"rmssd_ms": 1.0, "rr_sd_ms": -1.65}, 0.0, 65.0, -1.10)

    # Large SD with little median absolute deviation suggests sparse outliers,
    # ectopic beats, or missed detections rather than pervasive irregularity.
    ramp({"rr_sd_ms": 0.45, "rr_mad_ms": -1.0}, 0.0, 45.0, -2.00)

    # Broad intervals concentrated in few 50-ms bins suggest discrete rhythm
    # patterns (e.g. variable conduction or ectopy). This linear entropy floor
    # is deliberately approximate; the penalty is bounded at 2.4 score units.
    ramp(
        {"rr_sd_ms": 0.005, "rr_entropy_bits": -1.0},
        0.0, 1.50, -2.40, offset=2.00,
    )

    # Reproducible pre-QRS activity supports organized atrial activation.
    # Keep these contributions modest: T waves, flutter waves, signal gain,
    # noise, and fibrillatory activity can all affect these measurements.
    ramp({"p_corr_mean": 1.0}, 0.45, 0.90, -1.15)
    ramp({"p_avg_ptp_mv": 1.0}, 0.035, 0.160, -0.40)

    # Very large dispersion adds no further AF evidence and modestly raises
    # suspicion of detection errors. It does not veto an otherwise AF-like RR.
    ramp({"rr_cv": 1.0}, 0.45, 0.75, -0.75)

    # Beat count and median RR have no direct contribution. Rate alone does
    # not identify AF, and missing windows carry no reliable rhythm evidence.
    w1 = np.asarray(hidden_rows, dtype=np.float64)
    w2 = np.zeros((len(classes), len(hidden_rows)), dtype=np.float64)
    w2[af] = output_weights
    bias = np.zeros(len(classes), dtype=np.float64)
    bias[af] = -4.50
    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": bias,
        "W1": w1,
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": w2,
    }
