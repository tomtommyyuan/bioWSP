"""Hand-specified AF evidence; no data access or parameter estimation."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    hidden, offsets, effects = [], [], []

    def hinge(coefficients, offset, effect):
        row = np.zeros(len(features), dtype=float)
        for name, value in coefficients.items():
            row[idx[name]] = value
        hidden.append(row)
        offsets.append(float(offset))
        effects.append(float(effect))

    def clipped(coefficients, offset, width, effect):
        # effect * clip((dot(coefficients, x) + offset) / width, 0, 1)
        hinge(coefficients, offset, effect / width)
        hinge(coefficients, offset - width, -effect / width)

    def ramp(name, lower, upper, effect):
        clipped({name: 1.0}, -lower, upper - lower, effect)

    # Sustained irregularity, measured at several scales. Saturation prevents
    # a single large interval or a wildly noisy measurement dominating.
    ramp('rr_cv', 0.03, 0.20, 1.7)
    ramp('rr_mad_ms', 10.0, 80.0, 1.8)
    ramp('rmssd_norm', 0.045, 0.26, 1.0)
    ramp('pnn50', 0.08, 0.72, 2.0)
    ramp('rr_entropy_bits', 1.0, 3.0, 1.1)
    ramp('pnn20', 0.35, 0.90, 0.5)

    # A coherent pre-beat waveform supports organized atrial activity. Its
    # amplitude is weaker evidence because the channel is uncalibrated.
    ramp('p_corr_mean', -0.05, 0.80, -8.0)
    ramp('p_avg_ptp_mv', 0.015, 0.12, -1.0)

    # Independent irregular intervals have a turning-point ratio near 2/3.
    # Slow sinus modulation and nearly alternating intervals differ from this.
    clipped({'rr_tpr': -1.0}, 0.60, 0.30, -2.0)
    ramp('rr_tpr', 0.76, 0.96, -1.7)

    # Occasional ectopy/detection errors raise SD much more than robust MAD.
    clipped({'rr_sd_ms': 0.5, 'rr_mad_ms': -1.0}, -8.0, 50.0, -1.6)
    # A broad but low-entropy interval distribution suggests a few preferred
    # cycle lengths (e.g. patterned ectopy or discrete AV conduction ratios).
    clipped({'rr_sd_ms': 0.006, 'rr_entropy_bits': -1.0}, 1.7, 1.3, -2.2)
    # RMSSD / SD is about sqrt(2) for independent intervals, approaches 2
    # for alternating intervals, and falls below 1 for smooth modulation.
    clipped({'rmssd_norm': 1.0, 'rr_cv': -1.65}, -0.015, 0.08, -1.8)
    clipped({'rr_cv': 0.95, 'rmssd_norm': -1.0}, -0.015, 0.08, -1.0)

    # Fewer than five detected beats means the rhythm features are imputed.
    clipped({'n_beats': -1.0}, 12.0, 9.0, -3.0)

    W0 = np.zeros((len(classes), len(features)), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    W2 = np.zeros((len(classes), len(hidden)), dtype=float)
    af = classes.index('atrial_fibrillation')
    b[af] = -3.8
    W2[af] = effects
    return {'W0': W0, 'b': b, 'W1': np.array(hidden),
            'b1': np.array(offsets), 'W2': W2}
