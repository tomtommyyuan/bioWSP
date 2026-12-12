"""Hand-written, bounded physiological evidence for five sleep stages."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    hidden, offsets, outputs = [], [], []

    def evidence(terms, lower, upper, effects):
        """Add effects * clip((linear_measure - lower)/(upper-lower), 0, 1)."""
        row = np.zeros(len(features))
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient / (upper - lower)
        out = np.zeros(len(classes))
        for name, coefficient in effects.items():
            out[ci[name]] = coefficient
        hidden.extend([row, row.copy()])
        offsets.extend([-lower / (upper - lower), -upper / (upper - lower)])
        outputs.extend([out, -out])

    for name, value in {'W': 1.95, 'N1': 1.2, 'N2': 0.2, 'N3': -4.5, 'REM': 0.4}.items():
        b[ci[name]] = value

    # The recording median is dominated by wake. A reduction supports sleep;
    # even the epoch maximum remaining low is additional evidence of atonia.
    evidence({'emg_rel_uv': -1}, 0.03, 0.5,
             {'W': -1.7, 'N1': 0.5, 'N2': 0.8, 'N3': 2.8, 'REM': 1.0})
    evidence({'emg_max_rel_uv': -1}, 0.03, 0.5,
             {'W': -0.6, 'N2': 0.3, 'N3': 0.4, 'REM': 1.1})
    evidence({'emg_rel_uv': 1}, 0.0, 1.0, {'W': 1.2, 'N3': -2.0, 'REM': -1.0})

    # Beta relative to theta indicates desynchronisation and muscle activity.
    evidence({'fpz_beta_db': 0.6, 'fpz_theta_db': -0.6,
              'pz_beta_db': 0.4, 'pz_theta_db': -0.4}, -6, 4,
             {'W': 1.3, 'N1': -0.6, 'N2': -1.2, 'N3': -4.0, 'REM': -0.8})
    # Posterior alpha is the strongest available marker of relaxed wake.
    evidence({'pz_alpha_db': 1, 'pz_theta_db': -1}, -1, 7,
             {'W': 1.0, 'N1': -0.6, 'N2': -0.7, 'N3': -2.0, 'REM': -0.5})

    # A local sigma peak relative to both neighbouring bands supports N2.
    evidence({'fpz_sigma_db': 0.65, 'pz_sigma_db': 0.35,
              'fpz_alpha_db': -0.325, 'pz_alpha_db': -0.175,
              'fpz_beta_db': -0.325, 'pz_beta_db': -0.175}, -3, 4,
             {'W': -0.8, 'N1': -0.9, 'N2': 2.0, 'REM': -1.0})
    evidence({'fpz_sigma_db': 0.65, 'pz_sigma_db': 0.35,
              'fpz_theta_db': -0.65, 'pz_theta_db': -0.35}, -9, -1,
             {'N1': -0.6, 'N2': 1.8, 'REM': -0.8})
    evidence({'fpz_delta_db': 1}, 18, 28,
             {'W': -0.4, 'N2': 1.2, 'N3': 1.0})
    # R&K stages 3/4 require abundant >=75-uV slow waves.
    evidence({'fpz_slow_wave_share': 1}, 0.05, 0.30,
             {'W': -0.3, 'N1': -2.0, 'N2': -0.8, 'N3': 6.0, 'REM': -3.0})
    evidence({'fpz_delta_share': 0.7, 'pz_delta_share': 0.3}, 0.75, 0.94,
             {'N2': 0.4, 'N3': 2.0})
    evidence({'pz_slow_wave_share': 1}, 0.02, 0.14, {'N3': 1.2})
    # Large fast-band power makes a frontal slow wave more likely to be
    # movement contamination than physiological deep sleep.
    evidence({'fpz_beta_db': 0.6, 'pz_beta_db': 0.4}, 0, 10,
             {'W': 0.3, 'N3': -4.0})

    evidence({'fpz_theta_share': 0.6, 'pz_theta_share': 0.4}, 0.05, 0.16,
             {'N1': 1.0})
    evidence({'fpz_theta_share': 0.6, 'pz_theta_share': 0.4}, 0.08, 0.20,
             {'REM': 0.8})
    # EOG amplitude exceeding frontal delta suggests actual eye movements.
    evidence({'eog_db': 1, 'fpz_delta_db': -1}, 7, 18,
             {'N1': 0.3, 'N2': -0.2, 'REM': 0.7})
    evidence({'eog_mobility_hz': 1}, 4, 10, {'W': 0.6, 'N3': -1.0, 'REM': -0.5})
    evidence({'eog_mobility_hz': -1}, -4, -1.5, {'N1': 0.4, 'REM': 0.3})

    # Delta amplitude complements the cycle detector, which covers only
    # 0.5--2 Hz rather than the entire scoring delta band.
    evidence({'fpz_delta_db': 1}, 23, 29, {'N3': 3.0})
    evidence({'fpz_sigma_db': 0.65, 'pz_sigma_db': 0.35,
              'fpz_beta_db': -0.65, 'pz_beta_db': -0.35}, 0, 6,
             {'N2': 1.2, 'N1': -0.2, 'REM': -0.3})
    evidence({'eog_db': 1}, 30, 40, {'W': 0.7, 'N3': -1.0})
    # Deep sleep shifts power from sigma toward delta. Very large frontal
    # delta without posterior corroboration instead suggests ocular artefact.
    evidence({'fpz_delta_db': 1, 'fpz_sigma_db': -1}, 14, 24,
             {'N3': 1.0})
    evidence({'fpz_delta_db': 1, 'pz_delta_db': -1}, 8, 16,
             {'W': 0.3, 'N3': -2.0})
    evidence({'pz_theta_db': 1, 'pz_alpha_db': -1}, 3, 10, {'N1': 0.5})

    return {'W0': W0, 'b': b, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': np.asarray(outputs).T}
