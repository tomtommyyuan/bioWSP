import numpy as np

# Hand-set class prototypes (no fitting). Linear model = Gaussian naive Bayes with a pooled
# (shared) standard deviation per feature, written from textbook knowledge of R&K staging:
#   W   : high chin EMG, posterior alpha (eyes closed) / frontal beta (muscle), large EOG (blinks, saccades)
#   N1  : alpha drops out, theta rises, slow rolling eye movements, EMG below wake
#   N2  : spindles (sigma), K-complexes (some delta / slow waves), quiet EOG, low EMG
#   N3  : >20% of the epoch in >75 uV slow waves, delta dominant
#   REM : lowest EMG (atonia), theta / sawtooth, low delta, rapid eye movements, no spindles
# Each entry: feature -> (weight, pooled sd, {class: mean})
CLASSES = ["W", "N1", "N2", "N3", "REM"]

PROTO = {
    #                       w     sd      W      N1     N2     N3     REM
    "emg_rel_uv":         (1.0, 0.80, [0.00, -0.80, -1.30, -1.50, -2.00]),
    "emg_max_rel_uv":     (0.5, 0.90, [0.50, -0.30, -1.00, -1.20, -1.70]),
    "pz_alpha_share":     (1.0, 0.07, [0.18, 0.10, 0.06, 0.03, 0.09]),
    "fpz_beta_share":     (1.0, 0.06, [0.12, 0.05, 0.03, 0.01, 0.04]),
    "fpz_theta_share":    (0.6, 0.04, [0.07, 0.13, 0.11, 0.06, 0.14]),
    "pz_theta_share":     (0.6, 0.05, [0.10, 0.20, 0.15, 0.07, 0.20]),
    "fpz_sigma_share":    (1.0, 0.015, [0.020, 0.025, 0.045, 0.025, 0.022]),
    "pz_sigma_share":     (0.0,0.02, [0.025, 0.030, 0.055, 0.025, 0.025]),
    "fpz_delta_share":   (0.5, 0.12, [0.65, 0.68, 0.75, 0.88, 0.67]),
    # Fpz-Cz is a short bipolar lead, so its slow waves are smaller than on C4-A1 where R&K's 75 uV applies:
    # a stage-3 epoch shows well under 20 % of its time above the threshold here.
    "fpz_slow_wave_share": (1.0, 0.08, [0.03, 0.01, 0.04, 0.22, 0.01]),
    "pz_delta_share":     (0.7, 0.12, [0.45, 0.50, 0.65, 0.85, 0.50]),
    "pz_slow_wave_share": (0.5, 0.04, [0.005, 0.0, 0.01, 0.08, 0.0]),
    "fpz_delta_db":       (0.5, 4.0, [20.0, 19.0, 23.0, 28.0, 19.0]),
    "eog_db":             (0.7, 4.0, [34.0, 29.0, 25.0, 28.0, 28.0]),
    "eog_mobility_hz":    (0.4, 2.5, [7.0, 3.0, 4.0, 2.5, 4.0]),
    "eog_kurtosis":       (0.4, 2.0, [3.0, 1.0, 0.5, 0.3, 2.0]),
}

# Log prior per class: flattened shares (macro-F1 rewards predicting minority classes more often).
LOG_PRIOR = {"W": 2.3, "N1": -0.7, "N2": 1.0, "N3": 0.0, "REM": 0.0}

# Hidden ReLU units: nonlinear corrections a linear model cannot express.
# Each: (feature, threshold, sign, {class: weight on relu(sign * (x - threshold))})
SW_CAP = 0.25
HIDDEN = [
    # slow-wave share beyond the cap adds no more N3 evidence (movement / blink artefacts in wake reach 0.5)
    ("fpz_slow_wave_share", SW_CAP, +1, "cap"),
    # EMG not depressed: a sleep stage, N3 in particular, becomes unlikely
    ("emg_rel_uv", -0.5, +1, {"N3": -7.0, "N2": -2.0, "REM": -2.0}),
    # broadband muscle / movement noise reaching into beta: not N3, even when delta dominates the shares
    ("fpz_beta_db", 12.0, +1, {"N3": -0.5}),
    # Artefact detectors (movement, sweat, electrode pops in wake): EMG bursts, huge EOG, delta beyond
    # what real slow waves reach. They veto N3 (and to a lesser degree the other sleep stages).
    ("emg_max_rel_uv", 0.0, +1, {"N3": -3.0, "N2": -0.75}),
    # blinks / saccades (peaky EOG) are not slow-wave sleep
    ("eog_kurtosis", 3.0, +1, {"N3": -0.7}),
    ("eog_db", 38.0, +1, {"N3": -1.0, "N2": -0.7}),
    ("fpz_delta_db", 31.0, +1, {"N3": -1.5, "N2": -0.5}),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    for f, (w, sd, mus) in PROTO.items():
        for c, mu in zip(CLASSES, mus):
            k = cidx[c]
            W0[k, idx[f]] += w * mu / sd ** 2
            b[k] -= w * mu ** 2 / (2 * sd ** 2)
    for c, lp in LOG_PRIOR.items():
        b[cidx[c]] += lp
    H = len(HIDDEN)
    W1 = np.zeros((H, len(features)))
    b1 = np.zeros(H)
    W2 = np.zeros((len(classes), H))
    for h, (f, thr, sgn, outs) in enumerate(HIDDEN):
        W1[h, idx[f]] = sgn
        b1[h] = -sgn * thr
        if outs == "cap":
            # undo the linear slope of this feature above the threshold: x -> min(x, thr)
            outs = {c: -W0[cidx[c], idx[f]] for c in CLASSES}
        for c, v in outs.items():
            W2[cidx[c], h] = v
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
