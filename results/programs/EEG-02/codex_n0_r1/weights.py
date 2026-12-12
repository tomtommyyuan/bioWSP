import numpy as np


def build(features, classes):
    """Hand-written, recording-relative seizure evidence; no fitting or I/O.

    All thresholds and coefficients below are fixed physiological heuristics.
    The output is a ranking score, not a calibrated log odds or probability.
    """
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 37 or len(idx) != 37:
        raise ValueError("Expected 37 distinct EEG features")
    if len(classes) != 2 or set(classes) != {"non_ictal", "ictal"}:
        raise ValueError("Expected non_ictal and ictal classes")

    rows, offsets, gains = [], [], []

    def hinge(terms, offset, gain):
        """Add gain * relu(sum(weight * feature) + offset)."""
        row = np.zeros(len(features), dtype=np.float64)
        for name, weight in terms.items():
            row[idx[name]] = weight
        rows.append(row)
        offsets.append(float(offset))
        gains.append(float(gain))

    def ramp(terms, lower, upper, gain):
        """Add gain * clip(sum(weight * feature) - lower, 0, upper-lower)."""
        hinge(terms, -lower, gain)
        hinge(terms, -upper, -gain)

    # Increases of a few dB begin to count; increases of roughly 15--20 dB
    # saturate. Thus one enormous transient cannot buy unlimited evidence.
    # Channel means carry substantially more weight than channel maxima.
    amplitude_evidence = (
        ("line_length_mean_rel_db", 1.5, 16.0, 0.300),
        ("line_length_max_rel_db", 3.0, 20.0, 0.085),
        ("rms_mean_rel_db", 3.0, 15.0, 0.055),
        ("theta_mean_rel_db", 2.5, 15.0, 0.100),
        ("alpha_mean_rel_db", 3.0, 16.0, 0.100),
        ("beta_mean_rel_db", 4.0, 18.0, 0.065),
        ("theta_max_rel_db", 4.0, 18.0, 0.030),
        ("alpha_max_rel_db", 5.0, 20.0, 0.025),
        ("beta_max_rel_db", 6.0, 22.0, 0.020),
    )
    for name, lower, upper, gain in amplitude_evidence:
        ramp({name: 1.0}, lower, upper, gain)

    # Activity-dependent morphology corrections. For activity A and a
    # morphology cue R, relu(A - 4 + R) - relu(A - 4) is bounded in
    # magnitude by |R|. It contributes R once both hinges are active, and
    # usually contributes zero at baseline. This is a soft gate: exceptionally
    # low entropy can contribute a little even without increased activity.
    # Share the subtracted hinge between entropy and complexity corrections.
    activity = {
        "line_length_mean_rel_db": 0.75,
        "line_length_max_rel_db": 0.25,
    }
    hinge(activity, -4.0, -(0.45 + 0.18))
    hinge(
        {**activity, "entropy_mean": -20.0},
        -4.0 + 20.0 * 0.72,
        0.45,
    )
    hinge(
        {**activity, "complexity_mean": -2.0},
        -4.0 + 2.0 * 2.8,
        0.18,
    )

    # A weaker focal rhythm cue helps when only a few channels participate.
    # Channel extrema need not come from the same channel, so this is weak.
    hinge({"line_length_max_rel_db": 1.0}, -6.0, -0.12)
    hinge(
        {"line_length_max_rel_db": 1.0, "entropy_min": -14.0},
        -6.0 + 14.0 * 0.56,
        0.12,
    )

    # Muscle/high-frequency contamination: gamma approaching or exceeding
    # beta power, high mobility, and a broad spectrum jointly increase this
    # penalty. A relatively narrow beta rhythm need not activate it.
    muscle = {
        "gamma_mean_db": 0.55,
        "beta_mean_db": -0.55,
        "mobility_mean_hz": 0.30,
        "entropy_mean": 18.0,
    }
    muscle_origin = 0.30 * 16.0 + 18.0 * 0.77
    ramp(muscle, muscle_origin, muscle_origin + 10.0, -0.65)
    ramp(
        {
            "gamma_mean_rel_db": 1.0,
            "theta_mean_rel_db": -0.5,
            "alpha_mean_rel_db": -0.5,
        },
        8.0, 24.0, -0.08,
    )
    ramp({"mobility_min_hz": 1.0}, 19.0, 31.0, -0.12)
    ramp({"entropy_mean": 1.0}, 0.82, 0.96, -5.0)

    # Large RMS growth without comparable line-length growth suggests
    # slowing, drift or movement. Delta power alone never earns evidence,
    # but delta-rich seizures can still score through line length and rhythm.
    ramp(
        {"rms_mean_rel_db": 1.0, "line_length_mean_rel_db": -1.0},
        3.0, 15.0, -0.14,
    )
    ramp(
        {
            "delta_mean_db": 1.0,
            "theta_mean_db": -1.0,
            "rms_mean_rel_db": 0.75,
            "line_length_mean_rel_db": -0.75,
        },
        14.0, 30.0, -0.07,
    )
    hinge({"mobility_mean_hz": -1.0}, 3.0, -0.60)

    # Mild isolation penalties retain focal sensitivity while discounting
    # a single electrode transient. They are smaller than the activity terms.
    ramp(
        {"line_length_max_rel_db": 1.0, "line_length_mean_rel_db": -1.0},
        9.0, 23.0, -0.07,
    )
    ramp(
        {"rms_max_db": 1.0, "rms_mean_db": -1.0},
        18.0, 28.0, -0.06,
    )

    # Absolute amplitudes are used only for soft plausibility penalties:
    # about 400 uV mean / 1260 uV maximum is unusually large scalp EEG.
    ramp({"rms_mean_db": 1.0}, 52.0, 70.0, -0.28)
    ramp({"rms_max_db": 1.0}, 62.0, 80.0, -0.12)
    # Very weak or absent signals must not benefit from artificial regularity.
    hinge({"rms_mean_db": -1.0}, 10.0, -0.30)
    hinge({"line_length_mean_db": -1.0}, 40.0, -0.10)
    hinge({"line_length_mean_rel_db": -1.0}, -3.0, -0.08)

    if not 1 <= len(rows) <= 64:
        raise ValueError("Hidden layer exceeds the permitted size")
    ictal = classes.index("ictal")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[ictal] = -5.0  # Conservative heuristic flag threshold, not calibration.
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W2[ictal] = gains
    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(rows),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": W2,
    }
