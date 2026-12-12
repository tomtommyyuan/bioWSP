"""Hand-written sleep-stage classifier (no training).

Structure: a robust naive-Bayes model over ten hand-chosen "derived measurements" (linear combinations of the
28 inputs, mostly dB differences = log power ratios, which do not depend on a subject's EEG amplitude).
For every derived measurement I wrote down, from knowledge of R&K scoring and sleep physiology, what its
distribution looks like in each stage (a Gaussian or a mixture of two, plus a small uniform "outlier" floor so
that no single artefact-hit measurement can veto a stage).  The log of each density is evaluated at a few knots
and turned into a piecewise-linear function with flat ends; the hinges are the hidden ReLU units, and the class
specific slopes go into W2.  Logits = sum of weighted log-densities + hand-set class biases.
"""
import numpy as np

CLASSES = ["W", "N1", "N2", "N3", "REM"]

# ---------------------------------------------------------------------------------------------------------------
# Derived measurements: name -> (linear combination of inputs, weight of its log-likelihood, knots,
#                                per-class mixtures [(mixing weight, mean, sd), ...])
# ---------------------------------------------------------------------------------------------------------------
DERIVED = [
    # Occipital alpha dominance: Pz-Oz alpha minus theta (dB). Relaxed eyes-closed wake has a strong alpha rhythm;
    # R&K stage 1 is defined by alpha falling below half of the epoch and theta taking over.
    ("alpha_vs_theta_pz",
     {"pz_alpha_db": 1.0, "pz_theta_db": -1.0},
     1.0, [-7.0, -4.0, -2.0, 0.0, 3.0, 7.0],
     {"W": [(0.5, -0.5, 2.0), (0.5, 4.5, 2.2)],   # eyes open / eyes closed
      "N1": [(1, -2.0, 2.0)],
      "N2": [(1, -3.5, 1.8)],
      "N3": [(1, -4.5, 1.8)],
      "REM": [(1, -2.8, 2.0)]}),

    # Fast activity: beta minus theta, both channels (dB). Wake carries muscle artefact and desynchronised
    # EEG; it falls with sleep depth; REM/N1 are "activated" relative to N2/N3.
    ("beta_vs_theta",
     {"fpz_beta_db": 0.5, "pz_beta_db": 0.5, "fpz_theta_db": -0.5, "pz_theta_db": -0.5},
     0.8, [-11.0, -8.0, -5.5, -3.0, 0.0, 5.0],
     {"W": [(0.4, -2.5, 2.5), (0.6, 3.5, 3.5)],   # quiet / active wake
      "N1": [(1, -4.0, 2.2)],
      "N2": [(1, -6.7, 2.0)],
      "N3": [(1, -7.5, 2.5)],
      "REM": [(1, -4.3, 2.0)]}),

    # Spindle index: sigma minus the mean of its neighbours alpha and beta (dB), both channels. For a smooth
    # 1/f^a background this sits near -2.2 dB whatever a is; spindles lift it, alpha peaks or EMG lower it.
    ("spindle_index",
     {"fpz_sigma_db": 0.5, "fpz_alpha_db": -0.25, "fpz_beta_db": -0.25,
      "pz_sigma_db": 0.5, "pz_alpha_db": -0.25, "pz_beta_db": -0.25},
     0.8, [-7.0, -4.0, -2.5, -1.0, 0.5, 3.0],
     {"W": [(1, -4.5, 2.5)],
      "N1": [(1, -3.0, 1.7)],
      "N2": [(1, 0.0, 1.8)],
      "N3": [(1, -1.2, 2.0)],
      "REM": [(1, -3.2, 1.6)]}),

    # Delta minus theta, both channels (dB): slowing of the background with depth of NREM sleep; N1 and REM have
    # the most theta.
    ("delta_vs_theta",
     {"fpz_delta_db": 0.5, "fpz_theta_db": -0.5, "pz_delta_db": 0.5, "pz_theta_db": -0.5},
     0.8, [1.0, 4.0, 6.0, 8.0, 10.5, 14.0],
     {"W": [(1, 6.0, 3.5)],
      "N1": [(1, 5.0, 2.0)],
      "N2": [(1, 7.5, 1.8)],
      "N3": [(1, 11.0, 2.2)],
      "REM": [(1, 4.8, 1.9)]}),

    # Share of the epoch inside >=75 uV, 0.5-2 Hz waves (both channels summed): the R&K criterion for stages 3/4
    # (>20 % of the epoch); K-complexes give N2 a small amount; in wake only artefacts reach it.
    ("slow_wave_share",
     {"fpz_slow_wave_share": 1.0, "pz_slow_wave_share": 1.0},
     1.0, [0.0, 0.03, 0.08, 0.16, 0.28, 0.5],
     {"W": [(0.9, 0.0, 0.02), (0.1, 0.12, 0.15)],
      "N1": [(1, 0.0, 0.025)],
      "N2": [(0.55, 0.0, 0.02), (0.45, 0.07, 0.065)],
      "N3": [(1, 0.42, 0.18)],
      "REM": [(1, 0.0, 0.02)]}),

    # Chin EMG relative to the recording's median epoch (which is a wake level, since most epochs are wake).
    # Tone falls with sleep and is lowest in REM (atonia).
    ("emg_rel",
     {"emg_rel_uv": 1.0},
     0.7, [-3.0, -1.8, -1.0, -0.4, 0.1, 0.8],
     {"W": [(0.7, 0.35, 0.4), (0.3, -0.5, 0.7)],  # day / night-time wake
      "N1": [(1, -0.5, 0.7)],
      "N2": [(1, -1.0, 0.85)],
      "N3": [(1, -1.2, 0.9)],
      "REM": [(1, -1.6, 1.0)]}),

    # EOG variance relative to frontal delta power (dB): when no eyes move the EOG holds only frontal EEG, so the
    # ratio is low (N2, N3, where frontal slow waves also enter the EOG); eye movements raise it
    # (wake saccades and blinks, rapid eye movements of REM, slow rolling movements of N1).
    ("eog_vs_frontal_delta",
     {"eog_db": 1.0, "fpz_delta_db": -1.0},
     0.7, [-4.0, 0.0, 4.0, 8.0, 12.0, 18.0],
     {"W": [(0.5, 10.0, 4.0), (0.5, 17.0, 4.0)],
      "N1": [(1, 8.0, 4.0)],
      "N2": [(1, 3.0, 3.0)],
      "N3": [(1, 1.5, 3.0)],
      "REM": [(1, 10.0, 4.0)]}),

    # EOG kurtosis: isolated large deflections (blinks, saccades, rapid eye movements) on a quiet trace.
    ("eog_kurtosis",
     {"eog_kurtosis": 1.0},
     0.3, [-0.5, 0.5, 1.5, 3.0, 6.0, 12.0],
     {"W": [(0.5, 1.0, 1.5), (0.5, 5.0, 4.0)],
      "N1": [(1, 0.8, 1.2)],
      "N2": [(1, 0.8, 1.0)],
      "N3": [(1, 0.3, 0.8)],
      "REM": [(0.5, 0.8, 1.0), (0.5, 4.0, 3.0)]}),

    # EOG mobility: high when muscle activity rides on the EOG (wake), lowest when slow waves dominate (N3).
    ("eog_mobility",
     {"eog_mobility_hz": 1.0},
     0.4, [1.5, 2.5, 3.5, 5.0, 7.0, 12.0],
     {"W": [(0.5, 4.5, 2.0), (0.5, 9.0, 3.5)],
      "N1": [(1, 4.0, 1.5)],
      "N2": [(1, 4.5, 1.5)],
      "N3": [(1, 3.0, 1.0)],
      "REM": [(1, 3.5, 1.5)]}),

    # Absolute frontal delta power (dB): amplitude grows from N1/REM to N2 to N3 (age-dependent, so low weight).
    ("fpz_delta_power",
     {"fpz_delta_db": 1.0},
     0.4, [12.0, 17.0, 20.0, 23.0, 26.0, 31.0],
     {"W": [(1, 21.0, 5.0)],
      "N1": [(1, 19.5, 3.0)],
      "N2": [(1, 23.0, 3.0)],
      "N3": [(1, 28.0, 2.5)],
      "REM": [(1, 19.0, 3.0)]}),
]

OUTLIER_FLOOR = 0.02     # share of the uniform component in every class density (over the knot range)

# Class biases: a damped log prior (prior weight 0.6; the ambiguous night-time epochs are far less dominated by
# wake than the whole-day 68.8 %) plus a bonus for the stages whose F1 will be low (macro-F1 rewards predicting
# rare, hard stages more often than accuracy would).
PRIOR = {"W": 0.688, "N1": 0.056, "N2": 0.168, "N3": 0.027, "REM": 0.060}
PRIOR_WEIGHT = 0.6
BONUS = {"W": 0.0, "N1": 0.6, "N2": 0.2, "N3": 0.3, "REM": 0.3}

# Small linear term: an EMG burst inside the epoch (max minus median) points to movement / arousal.
EMG_BURST = {"W": 0.5, "N1": 0.3, "N2": 0.0, "N3": -0.2, "REM": 0.0}


def _log_density(x, mixture, lo, hi):
    p = np.zeros_like(x, dtype=float)
    for w, mu, sd in mixture:
        p += w * np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))
    p = (1.0 - OUTLIER_FLOOR) * p + OUTLIER_FLOOR / (hi - lo)
    return np.log(p)


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    nf, nc = len(features), len(classes)

    W0 = np.zeros((nc, nf))
    b = np.zeros(nc)
    W1_rows, b1_list, W2_cols = [], [], []

    for name, combo, weight, knots, dens in DERIVED:
        knots = np.asarray(knots, dtype=float)
        row = np.zeros(nf)
        for f, c in combo.items():
            row[idx[f]] += c
        # weighted log-density of every class at the knots
        V = np.zeros((nc, len(knots)))
        for c in classes:
            V[cidx[c]] = weight * _log_density(knots, dens[c], knots[0], knots[-1])
        V -= V.mean(axis=0, keepdims=True)          # only differences between classes matter
        slopes = np.diff(V, axis=1) / np.diff(knots)[None, :]   # (nc, K-1)
        # piecewise-linear interpolant, flat outside [knots[0], knots[-1]]:
        # g(z) = V0 + sum_j c_j relu(z - t_j), c_0 = s_0, c_j = s_j - s_{j-1}, c_{K-1} = -s_{K-2}
        K = len(knots)
        coef = np.zeros((nc, K))
        coef[:, 0] = slopes[:, 0]
        for j in range(1, K - 1):
            coef[:, j] = slopes[:, j] - slopes[:, j - 1]
        coef[:, K - 1] = -slopes[:, K - 2]
        b += V[:, 0]
        for j in range(K):
            W1_rows.append(row.copy())
            b1_list.append(-knots[j])
            W2_cols.append(coef[:, j])

    for c in classes:
        b[cidx[c]] += PRIOR_WEIGHT * np.log(PRIOR[c]) + BONUS[c]
        W0[cidx[c], idx["emg_max_rel_uv"]] += EMG_BURST[c]
        W0[cidx[c], idx["emg_rel_uv"]] -= EMG_BURST[c]

    W1 = np.array(W1_rows)
    b1 = np.array(b1_list)
    W2 = np.array(W2_cols).T
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
