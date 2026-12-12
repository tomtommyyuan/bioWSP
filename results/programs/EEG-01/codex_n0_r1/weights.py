import numpy as np


def build(features, classes):
    """Compile fixed physiological rules into a one-hidden-layer ReLU model.

    No observations, fitted parameters, randomness, or external resources are
    used. Thresholds are in the physical units specified in TASK.md. Each pair
    of hidden units implements a bounded ramp, so extreme artefacts cannot
    make an individual rule arbitrarily powerful.
    """
    fi = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    if len(ci) != 5 or set(ci) != {"W", "N1", "N2", "N3", "REM"}:
        raise ValueError("Expected the five sleep-stage class names")

    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    # A modest wake preference, rather than the full, very skewed epoch prior.
    # N1 is the intermediate state; REM and N3 need affirmative evidence.
    for stage, bias in {"W": 0.65, "N1": 0.10, "N2": -0.10,
                        "N3": -3.60, "REM": -0.55}.items():
        b[ci[stage]] = bias

    hidden_rows, hidden_biases, output_columns = [], [], []

    def ramp(coefficients, low, high, gains):
        """Add gains * clip((sum(coefficients*x)-low)/(high-low), 0, 1).

        Unless overridden, an N2 contribution also applies to N3. This makes
        slow-wave duration, rather than loss of spindles, decide N2 versus N3.
        """
        if not high > low:
            raise ValueError("Ramp endpoints must increase")
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[fi[name]] = coefficient / (high - low)
        gains = dict(gains)
        if "N2" in gains and "N3" not in gains:
            gains["N3"] = gains["N2"]
        column = np.zeros(len(classes), dtype=np.float64)
        for stage, gain in gains.items():
            column[ci[stage]] = gain
        hidden_rows.extend((row, row.copy()))
        hidden_biases.extend((-low / (high - low), -high / (high - low)))
        output_columns.extend((column, -column))

    # Posterior alpha peak: eyes-closed wake has alpha above the adjoining
    # theta and sigma bands. A little frontal evidence improves robustness.
    ramp({"pz_alpha_db": 0.85, "fpz_alpha_db": 0.15,
          "pz_theta_db": -0.85 * 0.70, "fpz_theta_db": -0.15 * 0.70,
          "pz_sigma_db": -0.85 * 0.30, "fpz_sigma_db": -0.15 * 0.30},
         0.0, 6.0, {"W": 2.00, "N1": -0.55, "N2": -0.80, "REM": -0.85})

    # Theta replacing alpha is evidence for sleep onset and REM. It also
    # occurs in deeper sleep, so it cannot decide the sleep stage by itself.
    ramp({"fpz_theta_db": 0.40, "pz_theta_db": 0.60,
          "fpz_alpha_db": -0.40, "pz_alpha_db": -0.60},
         0.0, 6.0, {"W": -0.65, "N1": 1.05, "N2": 0.30, "REM": 0.85})

    # Broad fast activity relative to theta identifies desynchronised wake
    # and muscle contamination. Beta is a wider band than theta, hence the
    # negative dB thresholds rather than requiring beta power to exceed theta.
    ramp({"fpz_beta_db": 0.45, "pz_beta_db": 0.55,
          "fpz_theta_db": -0.45, "pz_theta_db": -0.55},
         -9.0, -1.0,
         {"W": 2.25, "N1": -0.45, "N2": -0.95, "N3": -1.20, "REM": -0.55})
    ramp({"fpz_beta_db": 0.55, "pz_beta_db": 0.45},
         9.0, 19.0,
         {"W": 1.30, "N1": -0.55, "N2": -0.70, "N3": -1.10, "REM": -0.75})

    # A sigma bump above alpha and beta is the available spindle proxy.
    # Pure broad-band power or a steep spectral slope is weaker evidence.
    ramp({"fpz_sigma_db": 0.60, "pz_sigma_db": 0.40,
          "fpz_alpha_db": -0.60 * 0.55, "pz_alpha_db": -0.40 * 0.55,
          "fpz_beta_db": -0.60 * 0.45, "pz_beta_db": -0.40 * 0.45},
         -1.5, 2.5, {"W": -0.35, "N1": -1.05, "N2": 2.80, "REM": -1.45})
    # Discount a relative sigma peak if its absolute power is very small.
    ramp({"fpz_sigma_db": -0.60, "pz_sigma_db": -0.40},
         -1.0, 5.0, {"W": -0.05, "N1": 0.10, "N2": -0.65, "REM": 0.20})

    # Delta/theta ratio is less sensitive to electrode gain than delta power.
    # Frontal delta alone is insufficient: waking ocular artefacts can be big.
    delta_ratio = {"fpz_delta_db": 0.65, "pz_delta_db": 0.35,
                   "fpz_theta_db": -0.65, "pz_theta_db": -0.35}
    ramp(delta_ratio, 5.0, 13.0,
         {"W": -0.40, "N1": -0.65, "N2": 1.20, "REM": -1.00})
    ramp({"fpz_delta_db": -0.70, "pz_delta_db": -0.30},
         -18.0, -10.0, {"W": 0.10, "N1": 0.20, "N2": -1.00, "REM": 0.40})

    # A little large-wave activity can indicate N2 K complexes. Substantial
    # occupancy supplies the N3 override, centred near the R&K 20% criterion.
    # Both rewards saturate: movement producing huge waves is not unlimited
    # evidence for deep sleep.
    ramp({"fpz_slow_wave_share": 1.0}, 0.0, 0.10,
         {"W": -0.25, "N1": -0.70, "N2": 0.65, "REM": -0.95})
    ramp({"fpz_slow_wave_share": 1.0}, 0.08, 0.32, {"N3": 6.50})
    ramp({"pz_slow_wave_share": 1.0}, 0.0, 0.20,
         {"W": -0.05, "N1": -0.15, "N3": 0.70, "REM": -0.20})
    ramp(delta_ratio, 9.0, 15.0, {"N3": 0.30})

    # Ignore emg_uv: its recording offset makes absolute atonia unreliable.
    # Two scales accommodate moderate and larger drops below the predominantly
    # waking recording median. A low maximum corroborates sustained atonia.
    ramp({"emg_rel_uv": -1.0}, 0.02, 0.52,
         {"W": -1.15, "N1": 0.45, "N2": 0.60, "REM": 0.90})
    ramp({"emg_rel_uv": -1.0}, 0.50, 2.00,
         {"W": -0.45, "N1": -0.20, "N2": 0.15, "REM": 0.60})
    ramp({"emg_max_rel_uv": -1.0}, 0.02, 0.52,
         {"W": -0.55, "N1": -0.20, "N2": 0.15, "REM": 0.95})
    ramp({"emg_rel_uv": 1.0}, 0.05, 0.70,
         {"W": 1.65, "N1": -0.50, "N2": -0.55, "N3": -0.90, "REM": -1.55})
    # A brief burst is weaker than a persistently high median; REM can have
    # twitches, so maximum EMG does not act as a hard veto.
    ramp({"emg_max_rel_uv": 1.0}, 0.20, 1.50,
         {"W": 0.90, "N1": -0.10, "N2": -0.15, "REM": -0.65})

    # Slow eye movements weakly support N1/REM. EOG variance in excess of
    # frontal delta, low mobility, and suppressed maximum EMG jointly support
    # REM more strongly. The small capped gain limits confusion with blinks
    # or EEG leaking into EOG; quiet (tonic) REM can win without this rule.
    ramp({"eog_mobility_hz": -1.0}, -5.0, -2.0,
         {"W": 0.05, "N1": 0.25, "N2": -0.10, "REM": 0.35})
    ramp({"eog_db": 0.10, "fpz_delta_db": -0.10,
          "eog_mobility_hz": -1.0 / 6.0, "emg_max_rel_uv": -0.50},
         1.0 / 3.0, 4.0 / 3.0,
         {"W": 0.05, "N1": 0.10, "N2": -0.15, "REM": 0.65})

    # Impossible physiological EEG amplitudes indicate flat/failed channels.
    # Bias these otherwise ambiguous epochs toward the prevalent wake class.
    for channel in ("fpz", "pz"):
        ramp({channel + "_delta_db": -1.0}, 5.0, 20.0, {"W": 1.50})

    W1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.stack(output_columns, axis=1)
    if W1.shape[0] > 64:
        raise ValueError("Hidden layer exceeds the task's size limit")
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
