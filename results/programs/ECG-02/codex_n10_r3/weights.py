import numpy as np


def build(features, classes):
    """Hand-written physiological rules; no learned or data-dependent weights."""
    idx = {name: i for i, name in enumerate(features)}
    af = classes.index("atrial_fibrillation")
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    bias[af] = -4.5
    rows, offsets, coefficients = [], [], []

    def hinge(terms, offset, coefficient):
        row = np.zeros(len(features), dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.append(row)
        offsets.append(offset)
        coefficients.append(coefficient)

    def ramp(name, low, high, contribution):
        # Bounded evidence: an extreme observation cannot dominate the score.
        scale = contribution / (high - low)
        hinge({name: 1.0}, -low, scale)
        hinge({name: 1.0}, -high, -scale)

    # AF produces broad, persistent variation, not just one long RR interval.
    ramp("rr_cv", 0.04, 0.20, 1.5)
    # Relative robust dispersion reduces the influence of slow sinus
    # arrhythmia and preserves evidence in faster AF.
    hinge({"rr_mad_ms": 1.0, "rr_mean_ms": -0.07}, 25.0, 2.0 / 50.0)
    hinge({"rr_mad_ms": 1.0, "rr_mean_ms": -0.07}, -25.0, -2.0 / 50.0)
    ramp("rmssd_norm", 0.04, 0.24, 1.0)
    ramp("pnn50", 0.15, 0.75, 2.5)
    ramp("pnn20", 0.30, 0.85, 0.8)
    ramp("rr_entropy_bits", 1.0, 3.0, 1.0)

    # Independent random intervals have a turning-point ratio of about 2/3.
    ramp("rr_tpr", 0.40, 0.65, 1.2)
    ramp("rr_tpr", 0.76, 0.94, -1.5)

    # A repeatable pre-QRS waveform supports organized atrial activity.
    ramp("p_corr_mean", 0.25, 0.80, -3.0)
    ramp("p_avg_ptp_mv", 0.06, 0.20, -0.4)

    # Sparse ectopy increases SD much more than the robust MAD.
    hinge({"rr_sd_ms": 0.55, "rr_mad_ms": -1.0}, -10.0, -1.3 / 50.0)
    # Smooth respiratory modulation has small differences relative to its SD.
    hinge({"rr_sd_ms": 1.05, "rmssd_ms": -1.0}, 0.0, -1.0 / 60.0)
    # Alternating short/long intervals approach RMSSD = 2 * SD, whereas
    # uncorrelated AF intervals approach sqrt(2) * SD.
    hinge({"rmssd_ms": 1.0, "rr_sd_ms": -1.65}, -10.0, -1.0 / 45.0)
    # A few discrete RR lengths (ectopy or variable-block flutter) can have
    # large SD without the broad distribution expected from AF.
    hinge({"rr_sd_ms": 0.006, "rr_entropy_bits": -1.0}, 1.3, -2.0)
    # Extreme dispersion is more suspect for missed beats / detection noise.
    ramp("rr_cv", 0.45, 0.80, -1.05)
    # With <5 beats the remaining features are median-imputed, not evidence.
    ramp("n_beats", 4.0, 15.0, 3.0)
    bias[af] -= 3.0

    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[af] = coefficients
    return {"W0": w0, "b": bias, "W1": np.asarray(rows),
            "b1": np.asarray(offsets), "W2": w2}
