"""Hand-written AF score; no learned parameters or data-dependent state."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    af = classes.index('atrial_fibrillation')
    other = classes.index('other_rhythm')
    rows, offsets, gains = [], [], []

    def hinge(terms, threshold, gain):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient
        rows.append(row)
        offsets.append(-threshold)
        gains.append(gain)

    def ramp(terms, low, high, gain):
        # gain * clip((terms @ x - low) / (high - low), 0, 1)
        hinge(terms, low, gain / (high - low))
        hinge(terms, high, -gain / (high - low))

    # Broad RR dispersion, including a robust measure resistant to isolated
    # extra/missed detections and occasional premature beats.
    ramp({'rr_cv': 1}, 0.05, 0.23, 2.0)
    # Two rate-relative thresholds give shorter RR intervals credit for
    # correspondingly smaller absolute deviations.
    ramp({'rr_mad_ms': 1, 'rr_median_ms': -0.025}, 0, 35, 1.0)
    ramp({'rr_mad_ms': 1, 'rr_median_ms': -0.075}, 0, 40, 1.0)
    ramp({'pnn50': 1}, 0.20, 0.80, 1.7)
    ramp({'pnn20': 1}, 0.50, 0.95, 0.5)
    ramp({'rr_entropy_bits': 1}, 1.30, 3.30, 1.4)

    # Random sequences turn near 2/3 of the time. Slow sinus modulation turns
    # less often; near-perfect alternation is more suggestive of bigeminy.
    ramp({'rr_tpr': 1}, 0.43, 0.62, 0.8)
    ramp({'rr_tpr': 1}, 0.78, 0.97, -2.5)
    ramp({'rr_cv': 1.05, 'rmssd_norm': -1}, 0.01, 0.13, -2.0)
    # For independent RR intervals RMSSD / SD is about sqrt(2); a ratio
    # approaching two indicates alternating long and short intervals.
    ramp({'rmssd_norm': 1, 'rr_cv': -1.65}, 0.005, 0.08, -2.0)

    # SD much larger than MAD suggests a few outlying intervals, not diffuse
    # irregularity. Very large CV also stops being positive evidence.
    ramp({'rr_sd_ms': 1, 'rr_mad_ms': -2.8}, 25, 200, -1.0)
    ramp({'rr_cv': 1}, 0.45, 0.80, -0.6)
    # A wide but sparsely occupied RR histogram suggests discrete conduction
    # ratios, repeated ectopy, or detection errors rather than diffuse AF.
    ramp({'rr_sd_ms': 0.007, 'rr_entropy_bits': -1}, -1.4, 0.6, -2.0)

    # Repeatable pre-QRS morphology is strong evidence for organized atrial
    # activity. Bound the penalty; correlation is independent of signal gain,
    # while the less reliable, uncalibrated amplitude has a smaller influence.
    ramp({'p_corr_mean': 1}, 0.05, 0.85, -8.0)
    ramp({'p_avg_ptp_mv': 1}, 0.04, 0.18, -1.6)

    # Other features are imputed when fewer than five beats were detected.
    ramp({'n_beats': 1}, 0, 5, 2.0)

    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    b[af] = -6.1
    W1 = np.asarray(rows)
    b1 = np.asarray(offsets)
    W2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    W2[af] = np.asarray(gains)
    assert other != af and 1 <= len(rows) <= 64
    return dict(W0=W0, b=b, W1=W1, b1=b1, W2=W2)
