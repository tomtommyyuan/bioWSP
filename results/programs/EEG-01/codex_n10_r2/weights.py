import numpy as np


def build(features, classes):
    """Hand-written physiological evidence; no learned or data-derived weights."""
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    w0 = np.zeros((len(classes), len(features)), dtype=float)
    bias = np.zeros(len(classes), dtype=float)
    for name, value in dict(W=3.0, N1=1.5, N2=1.9, N3=-6.0, REM=1.7).items():
        bias[ci[name]] = value
    hidden, offsets, outputs = [], [], []

    def ramp(coefficients, lower, upper, **evidence):
        # clip((a.x - lower)/(upper-lower), 0, 1), exactly as two ReLUs.
        row = np.zeros(len(features), dtype=float)
        for name, value in coefficients.items():
            row[fi[name]] = value / (upper - lower)
        out = np.zeros(len(classes), dtype=float)
        for name, value in evidence.items():
            out[ci[name]] = value
        hidden.extend((row, row.copy()))
        offsets.extend((-lower / (upper - lower), -upper / (upper - lower)))
        outputs.extend((out, -out))

    # Relative muscle tone avoids the recorder-dependent DC offset.
    ramp({'emg_rel_uv': -1}, 0.05, 0.6, W=-2.8, N1=1.1, N2=1.6, N3=4.0, REM=2.4)
    ramp({'emg_max_rel_uv': -1}, 0.05, 0.8, W=-1.0, N1=0.2, N2=0.4, N3=0.6, REM=1.0)
    ramp({'emg_max_rel_uv': 1, 'emg_rel_uv': -1}, 0.1, 0.7, W=1.2, N1=0.9, N2=-0.3, N3=-0.5, REM=-1.0)
    ramp({'emg_rel_uv': 1}, 0.0, 0.8, W=1.4, N2=-0.6, N3=-0.6, REM=-0.6)
    ramp({'pz_alpha_share': 1}, 0.04, 0.14, N1=0.9)

    # Posterior alpha and substantial fast EEG support wakefulness.
    ramp({'pz_alpha_share': 1}, 0.15, 0.35, W=2.2, N1=-0.6, N2=-0.7, N3=-2.0, REM=-0.8)
    ramp({'pz_alpha_db': 1, 'pz_theta_db': -1}, 2.0, 8.0, W=1.3, N1=-0.4, N2=-0.5, REM=-0.5)
    # A fast-power fraction is less indicative of wake in very low-amplitude EEG.
    ramp({'fpz_beta_share': 1, 'fpz_beta_db': 0.005}, 0.06, 0.20, W=2.2, N1=-0.5, N2=-1.0, N3=-2.0, REM=-0.5)
    ramp({'pz_beta_share': 1, 'pz_beta_db': 0.005}, 0.08, 0.25, W=1.5, N1=-0.2, N2=-0.8, N3=-2.0, REM=-0.2)
    ramp({'fpz_beta_db': 1}, 8.0, 18.0, W=1.0, N2=-0.5, REM=-0.4)

    # Theta replacing alpha and low-amplitude mixed EEG characterize light sleep.
    ramp({'fpz_theta_db': 0.5, 'pz_theta_db': 0.5, 'fpz_alpha_db': -0.5, 'pz_alpha_db': -0.5},
         0.0, 6.0, N1=0.8, N2=0.4, REM=1.0)
    ramp({'fpz_theta_db': 1, 'fpz_delta_db': -1}, -16.0, -7.0, N1=1.2, REM=0.8, N3=-0.5)
    ramp({'fpz_delta_db': -1}, -22.0, -14.0, W=0.2, N1=1.5, N2=-0.8, N3=-1.2, REM=0.6)
    ramp({'fpz_delta_db': 1}, 22.0, 29.0, W=-0.6, N1=-0.9, N2=0.8, N3=0.8, REM=-1.0)
    ramp({'fpz_delta_share': 1}, 0.65, 0.90, W=-0.5, N1=-0.6, N2=0.5, N3=1.6, REM=-0.9)

    # Sigma prominence relative to neighboring bands is a spindle proxy.
    ramp({'fpz_sigma_db': 0.5, 'pz_sigma_db': 0.5, 'fpz_alpha_db': -0.5, 'pz_alpha_db': -0.5},
         -2.0, 3.0, W=-0.3, N1=-0.7, N2=1.7, REM=-1.5)
    ramp({'fpz_sigma_db': 1, 'fpz_beta_db': -1}, 2.0, 7.0, W=-0.7, N1=-0.4, N2=1.5, N3=1.2, REM=-1.0)
    ramp({'fpz_sigma_db': 1, 'fpz_theta_db': -1}, -9.0, -1.0, N1=-0.3, N2=1.2, N3=-0.5, REM=-0.9)
    ramp({'fpz_sigma_db': 1}, -2.0, 7.0, N2=1.1, REM=-0.6)

    # The R&K slow-wave definition is directly represented by these inputs.
    ramp({'fpz_slow_wave_share': 1}, 0.02, 0.18, W=-1.0, N1=-1.2, N2=-0.8, N3=5.0, REM=-1.5)
    ramp({'pz_slow_wave_share': 1}, 0.03, 0.18, N1=-0.4, N3=1.0, REM=-0.5)
    ramp({'pz_delta_db': 1}, 14.0, 24.0, N3=3.0)
    ramp({'pz_delta_db': 1, 'fpz_delta_db': -1}, -12.0, -4.0, N3=1.0)
    ramp({'pz_delta_share': 1}, 0.55, 0.85, N2=1.0, N3=3.0, REM=-0.4)

    # Eye movements support N1/REM; very large deflections also occur awake.
    ramp({'eog_db': 1}, 25.0, 35.0, W=0.6, N1=0.5, N3=-1.0, REM=0.6)
    ramp({'eog_db': 1}, 38.0, 46.0, W=0.9, N2=-0.3, N3=-0.4, REM=-0.5)
    ramp({'eog_mobility_hz': -1}, -5.0, -2.0, W=0.1, N1=1.3, N2=-0.7, N3=-1.0, REM=0.6)
    ramp({'eog_kurtosis': 1}, 2.0, 7.0, W=0.3, N1=-1.0, REM=0.8)
    ramp({'eog_mobility_hz': 1}, 6.0, 12.0, N1=-0.3, N2=0.3, N3=0.3, REM=-0.4)
    ramp({'emg_rel_uv': -1}, 0.5, 1.5, N1=-0.8, REM=0.8)
    ramp({'eog_db': 1, 'pz_delta_db': -1}, 10.0, 20.0, W=1.0, N2=-0.5, N3=-2.0, REM=0.2)
    ramp({'eog_db': 1, 'fpz_delta_db': -1}, 4.0, 14.0, W=2.0, N1=1.0, N2=-1.0, N3=-3.0, REM=0.4)

    return {'W0': w0, 'b': bias, 'W1': np.asarray(hidden),
            'b1': np.asarray(offsets), 'W2': np.asarray(outputs).T}
