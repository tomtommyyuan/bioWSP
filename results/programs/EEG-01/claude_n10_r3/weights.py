"""Hand-written sleep-stage classifier (no training, no fitting).

Core: a naive-Bayes / LDA-style linear model.  For a set of hand-chosen "derived
features" z_j = c_j . x (mostly dB differences = log power ratios, which do not
depend on the overall amplitude of a person's EEG), I write down my guess of the
mean of z_j in each stage and a pooled within-stage spread.  With Gaussian class
densities of shared variance, the log-likelihood of stage k is linear in z:

    logit_k += w_j * (mu_kj * z_j - mu_kj^2 / 2) / sd_j^2

w_j < 1 discounts features that carry overlapping information.  The bias holds a
softened log prior (macro-F1 rewards the rare stages, so the prior is shrunk).

Each derived feature is clamped to a plausible range [lo, hi] by two ReLU units
(z_clamped = z - relu(z - hi) + relu(lo - z)), so artefacts far outside the
physiological range cannot pile up unbounded evidence.  A flat channel (floor of
-40 dB) is detected by a step made of two ReLUs and its features are reset to a
neutral value.

A few more ReLU units add non-Gaussian rules: slow-wave content for N3, muscle
artefact and chin EMG at the recording's typical (waking) level for wake.
"""
import numpy as np

CLASSES = ["W", "N1", "N2", "N3", "REM"]

# (name, {feature: coef}, means for W N1 N2 N3 REM, pooled sd, weight, (lo, hi))
DERIVED = [
    # chin EMG relative to the recording's median epoch (median epoch is wake-like)
    ("emg_rel", {"emg_rel_uv": 1.0},
     [0.2, -0.7, -1.1, -1.3, -1.7], 0.8, 1.0, (-4.0, 1.0)),
    ("emg_max_rel", {"emg_max_rel_uv": 1.0},
     [0.5, -0.3, -0.8, -1.0, -1.3], 0.9, 0.4, (-3.6, 1.4)),
    # EOG: eye movements / blinks of wake, slow rolling movements of N1, REMs
    ("eog_db", {"eog_db": 1.0},
     [36.0, 31.0, 27.5, 29.5, 32.0], 4.0, 0.8, (18.0, 44.0)),
    ("eog_mob", {"eog_mobility_hz": 1.0},
     [6.5, 3.2, 3.0, 2.2, 3.8], 2.5, 0.6, (1.4, 14.0)),
    ("eog_kurt", {"eog_kurtosis": 1.0},
     [2.5, 1.0, 0.8, 0.4, 1.8], 2.5, 0.3, (-0.5, 10.0)),
    # Fpz-Cz relative spectrum
    ("fpz_theta_rel", {"fpz_theta_db": 1.0, "fpz_delta_db": -1.0},
     [-8.0, -6.0, -8.0, -12.0, -6.5], 2.5, 0.5, (-16.0, -2.0)),
    ("fpz_alpha_rel", {"fpz_alpha_db": 1.0, "fpz_delta_db": -1.0},
     [-10.0, -11.0, -12.5, -16.5, -11.5], 3.0, 0.4, (-22.0, -3.0)),
    ("fpz_spindle", {"fpz_sigma_db": 1.0, "fpz_alpha_db": -1.0},
     [-4.5, -4.0, -1.3, -2.5, -4.5], 1.8, 1.0, (-9.0, 3.0)),
    ("fpz_beta_rel", {"fpz_beta_db": 1.0, "fpz_delta_db": -1.0},
     [-9.0, -14.0, -17.0, -21.0, -14.5], 3.5, 0.8, (-27.0, 0.0)),
    # Pz-Oz: posterior alpha of relaxed wake, spindles, theta
    ("pz_alpha_idx", {"pz_alpha_db": 1.0, "pz_theta_db": -1.0},
     [-0.5, -4.0, -4.5, -6.5, -3.5], 3.0, 0.7, (-10.0, 6.0)),
    ("pz_spindle", {"pz_sigma_db": 1.0, "pz_alpha_db": -1.0},
     [-5.0, -4.0, -1.8, -3.0, -4.5], 2.0, 0.5, (-9.0, 3.0)),
    ("pz_theta_rel", {"pz_theta_db": 1.0, "pz_delta_db": -1.0},
     [-7.5, -5.5, -7.5, -11.0, -5.5], 2.5, 0.4, (-15.0, -1.0)),
    ("pz_beta_rel", {"pz_beta_db": 1.0, "pz_delta_db": -1.0},
     [-8.0, -12.5, -15.5, -19.5, -12.5], 3.5, 0.4, (-25.0, 2.0)),
    # absolute slow-wave amplitude
    ("fpz_delta_db", {"fpz_delta_db": 1.0},
     [19.5, 19.0, 24.0, 28.5, 19.0], 3.0, 0.4, (10.0, 32.0)),
    ("fpz_sws", {"fpz_slow_wave_share": 1.0},
     [0.02, 0.01, 0.05, 0.30, 0.01], 0.10, 0.6, (0.0, 0.5)),
    # eye-movement artefact vs cerebral delta: in N3 the EOG mostly carries the
    # frontal slow waves, in wake its variance far exceeds the EEG delta
    ("eog_minus_delta", {"eog_db": 1.0, "fpz_delta_db": -1.0},
     [16.0, 12.0, 3.5, 1.0, 12.5], 4.0, 1.0, (-4.0, 24.0)),
    # ocular artefact is frontal; genuine slow waves also reach Pz-Oz
    ("fpz_minus_pz_delta", {"fpz_delta_db": 1.0, "pz_delta_db": -1.0},
     [8.0, 5.5, 5.0, 5.0, 5.5], 3.0, 0.5, (-2.0, 14.0)),
]

PRIOR = np.array([0.688, 0.056, 0.168, 0.027, 0.060])
PRIOR_POWER = 0.4      # 0 = equal priors, 1 = true priors
CLASS_OFFSET = {"W": 1.5, "N1": 1.0, "N2": 0.0, "N3": -1.5, "REM": 0.0}

# hidden units: (name, {feature: coef}, bias, {class: output weight})
HIDDEN = [
    # slow waves beyond what N2 allows -> N3
    ("sws_hi", {"fpz_slow_wave_share": 10.0}, -1.5, {"N3": 2.0, "N2": -1.0}),
    # posterior slow waves too
    ("pz_sws", {"pz_slow_wave_share": 20.0}, -1.0, {"N3": 1.0}),
    # strong muscle activity in the EEG: wake (or movement), not deep sleep
    ("muscle", {"fpz_beta_db": 0.25, "fpz_delta_db": -0.25}, 2.5, {"W": 2.0, "N3": -2.0, "N2": -1.0}),
    # EMG clearly above the recording median: wake
    ("emg_hi", {"emg_rel_uv": 2.0}, -0.6, {"W": 1.5}),
    # chin EMG at or above the recording's median epoch (which is a wake epoch):
    # deep sleep and REM atonia are very unlikely
    ("emg_awake", {"emg_rel_uv": 1.0}, 0.5, {"W": 6.0, "N3": -4.0, "N2": -3.0, "REM": -4.0}),
    # delta beyond what sleep produces at Fpz-Cz: movement / electrode artefact
    ("delta_extreme", {"fpz_delta_db": 1.0}, -32.0, {"W": 1.0, "N3": -1.0}),
    # true N3 needs real delta on Pz-Oz as well (a flat Pz-Oz is handled below)
    ("pz_weak", {"pz_delta_db": -1.0}, 20.0, {"N3": -0.5}),
    ("pz_weak_cap", {"pz_delta_db": -1.0}, 12.0, {"N3": 0.5}),   # penalty at most 4
    # delta far stronger frontally than posteriorly: frontal artefact, not sleep
    ("frontal_only", {"fpz_delta_db": 1.0, "pz_delta_db": -1.0}, -7.0,
     {"W": 1.5, "N3": -2.0, "N2": -1.5}),
    ("frontal_only_cap", {"fpz_delta_db": 1.0, "pz_delta_db": -1.0}, -13.0,
     {"W": -1.5, "N3": 2.0, "N2": 1.5}),
    # posterior slow waves are hard to fake by eye movements
    ("pz_sw_any", {"pz_slow_wave_share": 50.0}, 0.0, {"N3": 1.0}),
    ("pz_sw_any_cap", {"pz_slow_wave_share": 50.0}, -2.0, {"N3": -1.0}),
    # R&K stage 3 needs >= 20% of the epoch in >= 75 uV slow waves; delta power
    # without such waves (drift, loose electrode) is not N3
    ("no_sw", {"fpz_slow_wave_share": -40.0}, 3.2, {"N3": -1.0}),
]

# flat-channel handling: channel -> (indicator feature, features of x set to the floor)
BANDS = ["delta", "theta", "alpha", "sigma", "beta"]
FLAT = {
    "eog": ("eog_db", {"eog_db": -40.0, "eog_mobility_hz": 0.0, "eog_kurtosis": 0.0}),
    "fpz": ("fpz_delta_db", dict([(f"fpz_{b}_db", -40.0) for b in BANDS]
                                 + [("fpz_slow_wave_share", 0.0)])),
    "pz": ("pz_delta_db", dict([(f"pz_{b}_db", -40.0) for b in BANDS]
                               + [("pz_slow_wave_share", 0.0)])),
}
# a typical epoch, used for the other channels when computing a flat channel's values
TYPICAL = {
    "fpz_delta_db": 21.0, "fpz_theta_db": 13.0, "fpz_alpha_db": 10.0, "fpz_sigma_db": 7.0,
    "fpz_beta_db": 7.0, "pz_delta_db": 15.0, "pz_theta_db": 8.0, "pz_alpha_db": 6.0,
    "pz_sigma_db": 2.5, "pz_beta_db": 3.0, "fpz_slow_wave_share": 0.03,
    "pz_slow_wave_share": 0.0, "eog_db": 32.0, "eog_mobility_hz": 4.5, "eog_kurtosis": 1.5,
    "emg_uv": 4.0, "emg_rel_uv": -0.3, "emg_max_rel_uv": 0.0,
}


def _contrib(z, mus, sd, w):
    mus = np.asarray(mus, float)
    return w * (mus * z - mus ** 2 / 2) / sd ** 2


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    order = np.array([cidx[c] for c in CLASSES])
    nf, nc = len(features), len(classes)
    W0 = np.zeros((nc, nf))
    b = np.zeros(nc)
    rows, biases, outs = [], [], []

    def add_unit(row, bias, out_vec):
        rows.append(row)
        biases.append(bias)
        o = np.zeros(nc)
        o[order] = out_vec
        outs.append(o)

    for name, comb, mus, sd, w, (lo, hi) in DERIVED:
        c = np.zeros(nf)
        for f, v in comb.items():
            c[idx[f]] += v
        a = w * np.asarray(mus, float) / sd ** 2       # slope per class
        W0[order] += np.outer(a, c)
        b[order] += -w * np.asarray(mus, float) ** 2 / (2 * sd ** 2)
        add_unit(c.copy(), -hi, -a)                      # relu(z - hi)
        add_unit(-c, lo, a)                              # relu(lo - z)

    for k, cname in enumerate(CLASSES):
        b[order[k]] += PRIOR_POWER * np.log(PRIOR[k]) + CLASS_OFFSET[cname]

    for name, comb, bias, o in HIDDEN:
        row = np.zeros(nf)
        for f, v in comb.items():
            row[idx[f]] += v
        add_unit(row, bias, np.array([o.get(c, 0.0) for c in CLASSES]))

    # flat channels: step(ind <= -30) adds (neutral contribution - flat contribution)
    for ch, (ind, floor) in FLAT.items():
        xf = dict(TYPICAL)
        xf.update(floor)
        comp = np.zeros(len(CLASSES))
        for name, comb, mus, sd, w, (lo, hi) in DERIVED:
            if not any(f in floor for f in comb):
                continue
            z_flat = np.clip(sum(v * xf[f] for f, v in comb.items()), lo, hi)
            z_neutral = float(np.mean(mus))
            comp += _contrib(z_neutral, mus, sd, w) - _contrib(z_flat, mus, sd, w)
        # rule units: replace their flat-channel output by their output on a typical epoch
        for name, comb, bias, o in HIDDEN:
            if not any(f in floor for f in comb):
                continue
            h_typ = max(sum(v * TYPICAL[f] for f, v in comb.items()) + bias, 0.0)
            h_flat = max(sum(v * xf[f] for f, v in comb.items()) + bias, 0.0)
            comp += (h_typ - h_flat) * np.array([o.get(c, 0.0) for c in CLASSES])
        r = np.zeros(nf)
        r[idx[ind]] = -1.0
        add_unit(r.copy(), -30.0, comp)       # relu(-30 - v)
        add_unit(r.copy(), -31.0, -comp)      # - relu(-31 - v)  -> step of height 1

    W1 = np.array(rows)
    b1 = np.array(biases)
    W2 = np.array(outs).T
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
