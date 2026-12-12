import numpy as np


def build(features, classes):
    """Build a fixed, physiology-based AF score; no learning or external inputs.

    Each pair of hidden units implements a bounded linear ramp. All cutoffs
    and contributions below are hand-selected, in the original feature units.
    """
    idx = {name: i for i, name in enumerate(features)}
    cls = {name: i for i, name in enumerate(classes)}
    required = (
        "n_beats", "rr_mean_ms", "rr_median_ms", "rr_sd_ms", "rr_cv",
        "rr_mad_ms", "rmssd_ms", "rmssd_norm", "pnn20", "pnn50",
        "rr_entropy_bits", "rr_tpr", "p_avg_ptp_mv", "p_corr_mean",
    )
    if len(features) != 14 or len(idx) != 14 or set(idx) != set(required):
        raise ValueError("Expected the 14 ECG feature names from TASK.md")
    if len(classes) != 2 or set(cls) != {"other_rhythm", "atrial_fibrillation"}:
        raise ValueError("Expected other_rhythm and atrial_fibrillation")

    rows, offsets, contributions = [], [], []

    def ramp(coefficients, low, high, gain):
        """Add gain * clip((sum(coefficient * feature) - low)/(high-low), 0, 1)."""
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient / (high - low)
        rows.extend((row.copy(), row.copy()))
        offsets.extend((-low / (high - low), -high / (high - low)))
        contributions.extend((gain, -gain))

    # AF usually produces both broad RR dispersion and large beat-to-beat
    # changes. Saturation prevents extreme artifacts from dominating.
    ramp({"rr_cv": 1.0}, 0.025, 0.20, 1.60)
    ramp({"rmssd_norm": 1.0}, 0.035, 0.27, 1.70)

    # Robust dispersion: subtract a small fraction of the typical interval
    # so the threshold partly follows heart rate. This is deliberately a
    # linear contrast, not an assertion that MAD/median is being calculated.
    robust_spread = {"rr_mad_ms": 1.0, "rr_median_ms": -0.025}
    ramp(robust_spread, 5.0, 65.0, 1.80)

    # Frequent changes and a broad occupancy of 50-ms RR bins distinguish
    # sustained irregularity from a few premature or missed detections.
    ramp({"pnn50": 1.0}, 0.10, 0.70, 1.35)
    ramp({"pnn20": 1.0}, 0.30, 0.90, 0.55)
    ramp({"rr_entropy_bits": 1.0}, 1.10, 3.00, 1.20)
    ramp({"rr_tpr": 1.0}, 0.36, 0.62, 0.50)

    # Small, bounded extensions retain some ordering among strongly
    # irregular windows without rewarding unlimited variability.
    ramp({"rr_cv": 1.0}, 0.20, 0.35, 0.25)
    ramp({"rmssd_norm": 1.0}, 0.27, 0.45, 0.20)
    ramp(robust_spread, 65.0, 120.0, 0.15)
    ramp({"rr_entropy_bits": 1.0}, 3.00, 3.80, 0.15)

    # Smooth RR modulation, as in respiratory sinus arrhythmia: successive
    # differences are small compared with overall dispersion and there are
    # relatively few turning points. For independent intervals, RMSSD/SD
    # is approximately sqrt(2), whereas smooth modulation lowers this ratio.
    ramp({"rr_cv": 1.0, "rmssd_norm": -1.0}, 0.01, 0.08, -1.30)
    ramp({"rr_tpr": -1.0}, -0.48, -0.28, -0.80)

    # Alternating short/long intervals can have large variability without
    # AF. Bigeminy pushes turning points toward one and RMSSD/SD toward two.
    ramp({"rr_tpr": 1.0}, 0.76, 0.96, -1.35)
    ramp({"rmssd_norm": 1.0, "rr_cv": -1.65}, 0.015, 0.12, -1.00)

    # Sparse outliers inflate SD while leaving MAD small. A broad but
    # low-entropy interval distribution also suggests a few discrete cycle
    # lengths, ectopy, variable conduction, or detector errors.
    ramp({"rr_sd_ms": 0.30, "rr_mad_ms": -1.0}, 5.0, 40.0, -1.30)
    ramp({"rr_cv": 4.50, "rr_entropy_bits": -1.0}, -1.00, -0.20, -1.40)

    # A consistent pre-QRS waveform supports organized atrial activity.
    # Keep this influence modest: T-wave overlap, noise and lead orientation
    # can affect correlation. Absolute pre-beat amplitude is intentionally
    # unused because its scale is not calibrated across these recordings.
    ramp({"p_corr_mean": -1.0}, -0.55, 0.10, 0.75)
    ramp({"p_corr_mean": 1.0}, 0.55, 0.90, -0.85)

    # Fewer than five beats means the rhythm features were median-imputed.
    # Discount their apparent evidence, leaving an intermediate score rather
    # than treating lack of detected beats as confident evidence of AF.
    ramp({"n_beats": -1.0}, -5.0, -4.0, -1.60)

    hidden = len(rows)
    if hidden > 64:
        raise ValueError("Hidden layer exceeds the task limit")
    af = cls["atrial_fibrillation"]
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W2 = np.zeros((len(classes), hidden), dtype=np.float64)
    b[af] = -4.20  # A hand-set operating point; ranking does not depend on it.
    W2[af] = np.asarray(contributions, dtype=np.float64)
    return {
        "W0": W0,
        "b": b,
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": W2,
    }
