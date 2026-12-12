"""A deterministic, hand-written sleep-staging score model.

No examples, learned parameters, or external state are used. Each hidden pair
implements a bounded physiological cue, with its thresholds in physical units.
"""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    class_idx = {name: i for i, name in enumerate(classes)}
    stages = ("W", "N1", "N2", "N3", "REM")
    if len(idx) != 28 or len(features) != 28:
        raise ValueError("Expected 28 distinct input features")
    if len(classes) != 5 or set(classes) != set(stages):
        raise ValueError("Expected W, N1, N2, N3, REM")

    hidden_rows, hidden_biases, output_columns = [], [], []

    def cue(terms, low, high, scores):
        """Add scores * clip((sum(terms * x) - low)/(high-low), 0, 1).

        clip(t, 0, 1) = relu(t) - relu(t - 1), so this is exactly
        representable by the permitted single hidden layer.
        Scores are always written in W, N1, N2, N3, REM order.
        """
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient / (high - low)
        column = np.zeros(len(classes), dtype=np.float64)
        for name, value in zip(stages, scores):
            column[class_idx[name]] = value
        hidden_rows.extend((row, row.copy()))
        hidden_biases.extend((-low / (high - low), -high / (high - low)))
        output_columns.extend((column, -column))

    def eeg_difference(first_band, second_band, frontal=0.65):
        return {
            "fpz_" + first_band + "_db": frontal,
            "pz_" + first_band + "_db": 1.0 - frontal,
            "fpz_" + second_band + "_db": -frontal,
            "pz_" + second_band + "_db": -(1.0 - frontal),
        }

    # Ambiguous epochs have a modest wake preference. These are heuristic
    # evidence scores, not log population priors or calibrated probabilities.
    b = np.zeros(len(classes), dtype=np.float64)
    for name, value in zip(stages, (1.20, 0.65, 0.05, -1.50, -0.35)):
        b[class_idx[name]] = value

    # Recording-relative EMG avoids relying on the recorder's arbitrary offset.
    # Median suppression supports sleep; suppression even of the maximum is
    # stronger evidence of sustained atonia. Large changes saturate.
    cue({"emg_rel_uv": -1}, 0.10, 1.00,
        (-1.45, 0.30, 0.45, 0.25, 0.70))
    cue({"emg_max_rel_uv": -1}, 0.10, 1.00,
        (-0.45, 0.10, 0.15, 0.10, 0.55))
    cue({"emg_rel_uv": -1}, 0.80, 2.30,
        (-0.25, -0.25, 0.10, 0.10, 0.60))
    cue({"emg_rel_uv": 1}, 0.05, 0.60,
        (1.00, -0.10, -0.35, -0.25, -0.50))
    cue({"emg_max_rel_uv": 1}, 0.25, 1.25,
        (0.70, 0.05, -0.20, -0.15, -0.30))

    # R&K stages 3/4 require high-amplitude slow waves. The main ramp is
    # centered on 20% occupancy, with a softer contribution from the posterior
    # lead (whose slow waves are typically smaller). Sparse waves also support N2.
    cue({"fpz_slow_wave_share": 1}, 0.08, 0.32,
        (-0.45, -1.10, -0.70, 6.00, -1.20))
    cue({"pz_slow_wave_share": 1}, 0.04, 0.22,
        (-0.20, -0.40, -0.10, 1.30, -0.40))
    cue({"fpz_slow_wave_share": 1}, 0.015, 0.10,
        (-0.15, -0.25, 0.35, 0.30, -0.25))
    cue({"fpz_delta_db": 0.7, "pz_delta_db": 0.3}, 22.0, 29.0,
        (-0.35, -0.60, 0.45, 0.85, -0.50))
    cue({"fpz_delta_share": 0.6, "pz_delta_share": 0.4}, 0.68, 0.90,
        (-0.25, -0.35, 0.30, 0.55, -0.30))

    # Sigma prominence against beta and alpha approximates spindle evidence.
    # Differences of band dB values are log power ratios and reduce dependence
    # on overall EEG amplitude. Absolute sigma provides a smaller support term.
    cue(eeg_difference("sigma", "beta"), 1.5, 7.0,
        (-0.40, -0.30, 1.50, 0.15, -0.50))
    cue(eeg_difference("sigma", "alpha"), -1.5, 3.5,
        (-0.15, -0.25, 0.85, 0.05, -0.30))
    cue({"fpz_sigma_db": 0.65, "pz_sigma_db": 0.35}, 3.0, 10.0,
        (0.00, -0.15, 0.55, 0.10, -0.15))

    # Posterior alpha supports relaxed wake, whereas widespread beta and large
    # fast-band amplitudes support active wake / muscle contamination.
    cue({"pz_alpha_share": 1}, 0.10, 0.30,
        (1.40, 0.15, -0.45, -0.35, -0.45))
    cue({"pz_alpha_db": 1, "pz_theta_db": -0.5, "pz_sigma_db": -0.5},
        1.0, 6.0, (1.00, 0.10, -0.30, -0.20, -0.35))
    cue({"fpz_beta_share": 0.4, "pz_beta_share": 0.6}, 0.10, 0.28,
        (1.25, 0.10, -0.50, -0.70, -0.30))
    cue({"fpz_beta_db": 0.6, "pz_beta_db": 0.4}, 10.0, 19.0,
        (1.00, 0.10, -0.25, -0.40, -0.30))

    # Light sleep: theta replacing alpha, appreciable theta fraction, and
    # relatively small delta amplitude. These support both N1 and REM.
    cue(eeg_difference("theta", "alpha", frontal=0.4), 0.0, 6.0,
        (-0.45, 0.65, 0.05, 0.00, 0.45))
    cue({"fpz_theta_share": 0.4, "pz_theta_share": 0.6}, 0.10, 0.23,
        (-0.30, 0.60, 0.00, -0.35, 0.35))
    cue({"fpz_delta_db": -0.65, "pz_delta_db": -0.35}, -24.0, -17.0,
        (0.10, 0.45, -0.35, -0.70, 0.50))

    # Eye activity is judged using both movement speed and EOG amplitude
    # relative to EEG delta. Eye movements alone cannot establish REM.
    cue({"eog_mobility_hz": -1}, -7.0, -2.0,
        (0.35, 0.40, -0.45, -0.25, 0.30))
    cue({"eog_db": 1, "fpz_delta_db": -0.7, "pz_delta_db": -0.3},
        4.0, 15.0, (0.45, 0.20, -0.40, -0.25, 0.55))
    cue({"eog_db": -1}, -27.0, -18.0,
        (-0.15, -0.10, 0.55, 0.20, 0.00))
    cue({"eog_kurtosis": 1}, 0.5, 6.0,
        (0.15, 0.10, -0.10, 0.00, 0.20))
    cue({"eog_mobility_hz": 1}, 5.0, 11.0,
        (0.00, -0.20, 0.30, 0.15, 0.05))

    # Joint evidence: eye activity and sustained EMG suppression strengthen REM.
    # Strong atonia can activate this even with quiet eyes (tonic REM).
    cue({"emg_rel_uv": -1.0, "emg_max_rel_uv": -0.5,
         "eog_db": 0.045, "fpz_delta_db": -0.0315,
         "pz_delta_db": -0.0135, "eog_mobility_hz": -0.08},
        0.5, 2.0, (0.00, -0.15, -0.30, -0.25, 0.80))

    # Very large eye signals with preserved tone often reflect waking activity.
    cue({"eog_db": 1, "emg_rel_uv": 4}, 34.0, 44.0,
        (0.60, -0.10, -0.20, -0.25, -0.15))
    # Frontal-only delta excess can be eye movement leaking into the EEG.
    cue({"fpz_delta_db": 1, "pz_delta_db": -1}, 9.0, 18.0,
        (0.25, 0.25, -0.20, -0.80, 0.20))
    cue(eeg_difference("theta", "sigma", frontal=0.5), 4.0, 10.0,
        (-0.05, 0.40, -0.20, 0.00, 0.30))
    # A slow-wave detector may count blinks. Apply a modest correction when
    # large slow eye activity, frontal slow waves, and preserved tone coexist.
    cue({"fpz_slow_wave_share": 2.0, "emg_rel_uv": 1.0,
         "eog_db": 0.10, "fpz_delta_db": -0.10,
         "eog_mobility_hz": -0.20},
        0.5, 1.5, (0.70, 0.00, -0.10, -0.70, -0.10))

    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": b,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": np.stack(output_columns, axis=1),
    }
