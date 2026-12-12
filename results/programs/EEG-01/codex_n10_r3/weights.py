"""Deterministic, hand-written physiological evidence for five sleep stages.

Each ramp below is a clipped affine measurement, implemented by two ReLUs.
All cutoffs and evidence strengths are constants chosen by hand.
"""

import numpy as np


def build(features, classes):
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    w0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    bias = np.array([{'W': 3.4, 'N1': 2.9, 'N2': 1.4,
                      'N3': -0.95, 'REM': 1.1}[c] for c in classes])
    rows, offsets, outputs = [], [], []

    def ramp(measurement, low, high, evidence):
        """Add evidence * clip((measurement - low)/(high - low), 0, 1)."""
        row = np.zeros(len(features), dtype=np.float64)
        for name, scale in measurement.items():
            row[fi[name]] = scale / (high - low)
        out = np.zeros(len(classes), dtype=np.float64)
        for name, strength in evidence.items():
            out[ci[name]] = strength
        rows.extend((row, row.copy()))
        offsets.extend((-low / (high - low), -high / (high - low)))
        outputs.extend((out, -out))

    # Tone is relative to a recording's largely waking baseline. Two scales
    # accommodate both small and large differences in the recorder envelope.
    ramp({'emg_rel_uv': -1}, 0.05, 0.55,
         {'W': -1.7, 'N1': 0.65, 'N2': 0.9, 'N3': 0.8, 'REM': 1.15})
    ramp({'emg_rel_uv': -1}, 0.55, 2.5,
         {'W': -0.6, 'N1': -0.35, 'N2': 0.4, 'N3': 0.5, 'REM': 0.85})
    ramp({'emg_rel_uv': 1}, 0.0, 0.6,
         {'W': 1.5, 'N1': -0.2, 'N2': -0.5, 'N3': -0.7, 'REM': -1.0})
    ramp({'emg_max_rel_uv': -1}, 0.1, 1.5,
         {'W': -0.4, 'N2': 0.2, 'N3': 0.2, 'REM': 0.9})
    ramp({'emg_max_rel_uv': 1}, 0.5, 3.0,
         {'W': 0.8, 'N2': -0.2, 'N3': -0.3, 'REM': -0.6})

    # Posterior alpha distinguishes relaxed wake from theta-dominant sleep.
    ramp({'pz_alpha_db': 1, 'pz_theta_db': -1}, -1.0, 5.0,
         {'W': 1.8, 'N1': -0.25, 'N2': -0.7, 'N3': -1.0, 'REM': -0.8})
    ramp({'fpz_delta_db': 1, 'pz_delta_db': -1}, 8, 18,
         {'W': 0.8, 'N2': -0.8, 'N3': -1.0, 'REM': 0.2})
    ramp({'fpz_beta_db': 0.5, 'pz_beta_db': 0.5}, 7, 18,
         {'W': 3.0, 'N1': -0.5, 'N2': -2.5, 'N3': -4.0, 'REM': -0.6})
    ramp({'pz_beta_share': 1}, 0.12, 0.32,
         {'W': 0.9, 'N2': -0.5, 'N3': -0.7, 'REM': 0.1})

    # Spindle-band prominence relative to theta and broadband fast power.
    ramp({'fpz_sigma_db': 1, 'fpz_theta_db': -1}, -7, 0,
         {'N1': -0.6, 'N2': 1.2, 'N3': -0.1, 'REM': -0.9})
    ramp({'pz_sigma_db': 1, 'pz_alpha_db': -1}, -5, 1,
         {'W': -0.4, 'N1': -0.6, 'N2': 1.4, 'REM': -0.6})
    ramp({'fpz_sigma_db': 1, 'fpz_beta_db': -1}, 2, 9,
         {'W': -0.3, 'N1': -0.3, 'N2': 1.0, 'N3': 0.1, 'REM': -0.4})
    ramp({'fpz_sigma_db': 1}, 3, 12,
         {'N2': 1.2, 'N1': -0.2, 'REM': -0.25})

    # High-amplitude slow waves are the direct R&K criterion for deep sleep.
    ramp({'fpz_slow_wave_share': 1}, 0.04, 0.25,
         {'W': -0.6, 'N1': -1.4, 'N2': 0.1, 'N3': 4.8, 'REM': -1.9})
    ramp({'pz_slow_wave_share': 1}, 0.02, 0.16,
         {'W': -0.3, 'N1': -0.5, 'N3': 1.6, 'REM': -0.7})
    ramp({'fpz_delta_db': 1}, 21, 30,
         {'W': -0.3, 'N1': -0.4, 'N2': 0.8, 'N3': 1.1, 'REM': -0.6})
    ramp({'pz_delta_db': 1}, 17, 26,
         {'N1': -0.3, 'N2': 0.5, 'N3': 0.7, 'REM': -0.4})
    ramp({'fpz_delta_share': 1}, 0.75, 0.93,
         {'N2': 0.9, 'N3': 0.9, 'REM': -0.3})
    ramp({'fpz_delta_db': 1, 'fpz_theta_db': -1}, 8, 15,
         {'N3': 1.4, 'REM': -0.2})
    ramp({'pz_delta_share': 1}, 0.65, 0.9,
         {'N3': 1.1})
    ramp({'pz_beta_share': 1}, 0.06, 0.2,
         {'N3': -2.5})
    ramp({'eog_db': 1, 'fpz_delta_db': -1}, 8, 18,
         {'N3': -2.0, 'N2': -0.4, 'REM': 0.4})
    ramp({'pz_delta_db': -1}, -22, -12,
         {'N3': -2.0})

    # Theta without alpha or spindles supports light sleep and REM.
    ramp({'fpz_theta_db': 1, 'fpz_alpha_db': -1}, 2, 8,
         {'W': -0.3, 'N1': 0.8, 'N2': 0.2, 'REM': 0.6})
    ramp({'pz_theta_share': 1}, 0.12, 0.28,
         {'W': -0.2, 'N1': 0.8, 'N2': -0.2, 'REM': 0.7})
    ramp({'fpz_theta_db': 1}, 6, 15,
         {'N1': -0.5, 'N2': 0.35, 'REM': 0.4})

    # Slow eye motion is compatible with N1/REM; sparse large movements
    # increase REM evidence. Fast EOG tends to reflect wake or muscle noise.
    ramp({'eog_mobility_hz': -1}, -5, -1.5,
         {'N1': 0.45, 'REM': 0.65})
    ramp({'eog_mobility_hz': 1}, 6, 13,
         {'W': 0.6, 'N1': -0.2, 'REM': -0.3})
    ramp({'eog_db': 1}, 26, 38,
         {'W': 1.5, 'N2': -0.7, 'N3': -0.3, 'REM': 0.25})
    ramp({'eog_kurtosis': 1}, 1, 7,
         {'W': 0.2, 'N1': -0.15, 'REM': 0.35})
    ramp({'fpz_sigma_db': 1, 'fpz_alpha_db': -1}, -4, 2,
         {'W': -0.2, 'N1': -0.3, 'N2': 0.7, 'REM': -0.5})
    ramp({'fpz_theta_share': 1}, 0.08, 0.20,
         {'N1': 0.8, 'N2': -0.4, 'REM': 0.3})

    return {'W0': w0, 'b': bias, 'W1': np.array(rows),
            'b1': np.array(offsets), 'W2': np.array(outputs).T}
