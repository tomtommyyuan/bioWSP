"""Hand-written physiological evidence scores; no learned parameters.

Each cue is a clipped affine ramp. Two ReLU units implement each ramp
exactly, so even an extreme measurement has a bounded contribution.
Votes below are ordered W, N1, N2, N3, REM.
"""

import numpy as np


STAGES = ("W", "N1", "N2", "N3", "REM")
BASE = (1.10, 0.10, 0.00, -2.00, -0.20)

# (description, affine feature coefficients, lower end, upper end, votes)
# Thresholds and votes are manual physiological judgments, not estimates
# of class-conditional statistics. The absolute EMG envelope is unused.
CUES = (
    ("reduced chin tone", {"emg_rel_uv": -1}, 0.25, 1.75,
     (-1.70, 0.35, 0.60, 0.50, 0.90)),
    ("very low chin tone", {"emg_rel_uv": -1}, 1.50, 3.50,
     (-0.40, -0.15, 0.05, 0.10, 0.80)),
    ("sustained low chin tone", {"emg_max_rel_uv": -1}, 0.20, 1.80,
     (-0.40, 0.00, 0.20, 0.20, 0.70)),
    ("chin tone near waking baseline", {"emg_rel_uv": 1}, -0.50, 0.50,
     (1.80, -0.40, -0.60, -0.70, -1.00)),
    ("chin activity within epoch", {"emg_max_rel_uv": 1, "emg_rel_uv": -1},
     0.50, 2.50, (0.80, 0.05, -0.10, -0.15, -0.35)),

    # Alpha must stand above neighboring frequencies: absolute alpha
    # power alone also rises with the overall EEG amplitude during sleep.
    ("posterior alpha peak",
     {"pz_alpha_db": 1, "pz_theta_db": -0.60, "pz_sigma_db": -0.40},
     -1.00, 5.00, (2.20, -0.40, -0.50, -0.30, -0.70)),
    ("posterior alpha fraction", {"pz_alpha_share": 1}, 0.13, 0.32,
     (1.20, -0.20, -0.30, -0.20, -0.30)),
    ("frontal alpha peak",
     {"fpz_alpha_db": 1, "fpz_theta_db": -0.50, "fpz_sigma_db": -0.50},
     0.00, 5.00, (0.65, -0.15, -0.20, -0.10, -0.30)),
    ("large fast EEG power", {"fpz_beta_db": 0.50, "pz_beta_db": 0.50},
     3.00, 13.00, (2.00, -0.40, -0.70, -1.00, -0.80)),
    ("large fast EEG fraction", {"fpz_beta_share": 0.50, "pz_beta_share": 0.50},
     0.10, 0.28, (1.00, -0.15, -0.45, -0.60, -0.30)),
    ("fast EEG relative to theta",
     {"fpz_beta_db": 0.50, "pz_beta_db": 0.50,
      "fpz_theta_db": -0.50, "pz_theta_db": -0.50},
     -5.00, 1.00, (0.90, -0.30, -0.65, -0.60, -0.60)),

    # Thirty-second spectra dilute individual spindles. Modest sigma
    # prominence, absolute sigma, and sigma/beta contrast supply separate
    # supporting evidence; broadband fast activity has its own wake votes.
    ("frontal spindle prominence",
     {"fpz_sigma_db": 1, "fpz_theta_db": -0.50, "fpz_alpha_db": -0.50},
     -5.00, 0.00, (-0.30, -0.60, 1.60, 0.20, -0.80)),
    ("posterior spindle prominence",
     {"pz_sigma_db": 1, "pz_theta_db": -0.50, "pz_alpha_db": -0.50},
     -5.00, 0.00, (-0.15, -0.40, 1.00, 0.15, -0.60)),
    ("frontal sigma amplitude", {"fpz_sigma_db": 1}, 0.00, 9.00,
     (0.00, -0.10, 0.80, 0.10, -0.20)),
    ("posterior sigma amplitude", {"pz_sigma_db": 1}, -3.00, 6.00,
     (0.00, -0.10, 0.50, 0.10, -0.20)),
    ("sigma above beta",
     {"fpz_sigma_db": 0.50, "pz_sigma_db": 0.50,
      "fpz_beta_db": -0.50, "pz_beta_db": -0.50},
     3.00, 9.00, (-0.15, -0.20, 0.85, 0.35, -0.25)),

    ("posterior delta dominance", {"pz_delta_share": 1}, 0.55, 0.82,
     (-0.70, -0.20, 0.65, 0.80, -0.25)),
    ("large frontal delta", {"fpz_delta_db": 1}, 21.00, 29.00,
     (-0.40, -0.30, 0.70, 0.90, -0.60)),
    ("large posterior delta", {"pz_delta_db": 1}, 16.00, 25.00,
     (-0.45, -0.20, 0.60, 0.90, -0.50)),
    # R&K stage 3 starts at 20% high-amplitude slow waves. Use a softened
    # boundary around that occupancy, with the frontal lead primary.
    ("frontal high-amplitude slow waves", {"fpz_slow_wave_share": 1},
     0.12, 0.26, (-0.70, -0.80, -1.60, 5.80, -1.00)),
    ("posterior high-amplitude slow waves", {"pz_slow_wave_share": 1},
     0.08, 0.24, (-0.35, -0.40, -0.80, 3.40, -0.60)),
    ("occasional frontal slow waves", {"fpz_slow_wave_share": 1},
     0.025, 0.12, (-0.35, -0.15, 0.50, 0.30, -0.45)),

    ("theta replacing alpha",
     {"fpz_theta_db": 0.50, "pz_theta_db": 0.50,
      "fpz_alpha_db": -0.50, "pz_alpha_db": -0.50},
     1.00, 7.00, (-0.50, 0.80, 0.15, 0.15, 0.60)),
    ("theta fraction", {"fpz_theta_share": 0.50, "pz_theta_share": 0.50},
     0.09, 0.20, (-0.10, 0.80, -0.15, -0.40, 0.45)),
    ("theta relative to delta",
     {"fpz_theta_db": 0.50, "pz_theta_db": 0.50,
      "fpz_delta_db": -0.50, "pz_delta_db": -0.50},
     -12.00, -5.00, (-0.20, 0.65, -0.25, -0.60, 0.45)),
    ("low-amplitude mixed EEG", {"fpz_delta_db": -0.50, "pz_delta_db": -0.50},
     -20.00, -12.00, (0.60, 0.45, -0.40, -0.80, 0.25)),

    ("large ocular activity", {"eog_db": 1}, 30.00, 40.00,
     (1.50, 0.10, -0.50, -0.50, 0.10)),
    ("ocular power above EEG delta",
     {"eog_db": 1, "fpz_delta_db": -0.50, "pz_delta_db": -0.50},
     5.00, 15.00, (0.35, 0.40, -0.40, -0.30, 0.50)),
    ("slow ocular activity", {"eog_mobility_hz": -1}, -7.00, -2.00,
     (0.00, 0.40, -0.20, 0.00, 0.65)),
    ("intermittent ocular deflections", {"eog_kurtosis": 1}, 1.00, 6.00,
     (0.25, 0.05, -0.10, -0.05, 0.45)),
    ("nearly absent EEG", {"fpz_delta_db": -0.50, "pz_delta_db": -0.50},
     10.00, 30.00, (2.00, -1.00, -2.00, -2.00, -1.00)),
    # Joint evidence: an ocular feature alone cannot supply this bonus
    # under normal tone. This is an affine combination, not a product or
    # an additional hidden layer.
    ("low tone with ocular activity",
     {"emg_rel_uv": -1, "eog_mobility_hz": -0.10, "eog_db": 0.03,
      "fpz_delta_db": -0.015, "pz_delta_db": -0.015},
     0.10, 1.60, (0.00, -0.05, -0.10, -0.10, 0.70)),
)


def build(features, classes):
    """Return only deterministic numpy weights in the requested name order."""
    index = {name: i for i, name in enumerate(features)}
    if len(index) != len(features) or len(features) != 28:
        raise ValueError("Expected 28 unique feature names")
    if len(classes) != 5 or set(classes) != set(STAGES):
        raise ValueError("Expected W, N1, N2, N3 and REM exactly once")

    order = [STAGES.index(name) for name in classes]
    hidden = 2 * len(CUES)
    if not 1 <= hidden <= 64:
        raise ValueError("Hidden layer exceeds the task limit")
    w1 = np.zeros((hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    w2 = np.zeros((len(classes), hidden), dtype=np.float64)

    for i, (_, coefficients, lo, hi, votes) in enumerate(CUES):
        width = hi - lo
        for feature, coefficient in coefficients.items():
            w1[2 * i, index[feature]] = coefficient / width
            w1[2 * i + 1, index[feature]] = coefficient / width
        b1[2 * i] = -lo / width
        b1[2 * i + 1] = -hi / width
        output = np.asarray(votes, dtype=np.float64)[order]
        w2[:, 2 * i] = output
        w2[:, 2 * i + 1] = -output

    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": np.asarray(BASE, dtype=np.float64)[order],
        "W1": w1,
        "b1": b1,
        "W2": w2,
    }
