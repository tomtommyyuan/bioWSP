import numpy as np

# Hand-written sleep stager (no training).
#
# Every input that is used (a feature, or a hand-written difference of two features) is first
# clipped to the range where it carries information about the stage (two ReLUs per input:
# clip(x, lo, hi) = lo + relu(x - lo) - relu(x - hi)), so that artefacts (movement, electrode pops,
# flat channels) cannot push a logit arbitrarily far.
# On the clipped inputs each stage gets a shared-variance Gaussian (LDA-like) score from class means
# that are written down from the physiology of the stages (R&K) and from the feature ranges in TASK.md:
#   logit_k = sum_j r_j * (mu_kj * c_j - mu_kj^2 / 2) / sd_j^2 + bias_k
# r_j is a hand-set reliability weight that down-weights correlated or artefact-prone inputs.
# A few one-sided ReLU rules add evidence that the Gaussian score cannot express (EXTRA).

CLASSES = ["W", "N1", "N2", "N3", "REM"]


def lin(**coef):
    return coef


# input: (means for W, N1, N2, N3, REM), pooled within-stage sd, reliability, (clip lo, clip hi)
# an input is a feature name or a dict {feature: coefficient} for a linear combination
TABLE = [
    # chin tone relative to the recording (median epoch ~ wake): wake ~0, NREM lower, REM lowest
    ("emg_rel_uv",      (0.2, -0.5, -1.3, -1.6, -2.0), 0.8, 1.5, (-2.6, 0.6)),
    # muscle / desynchronised activity in the frontal EEG: wake
    ("fpz_beta_db",     (10.0, 4.0, 2.0, 1.5, 3.0), 4.0, 0.8, (-1.0, 15.0)),
    ("fpz_beta_share",  (0.12, 0.05, 0.02, 0.01, 0.04), 0.05, 0.4, (0.0, 0.2)),
    # occipital alpha: relaxed wake with eyes closed; drops out at sleep onset
    ("pz_alpha_share",  (0.18, 0.10, 0.05, 0.03, 0.08), 0.07, 0.8, (0.02, 0.32)),
    # slow activity grows with NREM depth; Pz-Oz is little affected by blinks
    ("pz_delta_share",  (0.45, 0.55, 0.70, 0.85, 0.55), 0.12, 0.6, (0.30, 0.95)),
    ("fpz_delta_share", (0.60, 0.65, 0.78, 0.88, 0.68), 0.10, 0.4, (0.40, 0.95)),
    ("pz_delta_db",     (15.0, 17.0, 21.0, 25.0, 16.0), 3.0, 0.6, (11.0, 28.0)),
    # slow waves >= 75 uV: stages 3 and 4 have them in more than 20 % of the epoch (scored on EEG)
    ("pz_slow_wave_share",  (0.00, 0.00, 0.015, 0.08, 0.00), 0.035, 0.8, (0.0, 0.15)),
    ("fpz_slow_wave_share", (0.03, 0.01, 0.05, 0.30, 0.01), 0.10, 0.5, (0.0, 0.40)),
    # sleep spindles: stage 2
    ("fpz_sigma_share", (0.020, 0.025, 0.045, 0.020, 0.022), 0.015, 0.6, (0.005, 0.08)),
    ("pz_sigma_share",  (0.030, 0.040, 0.070, 0.030, 0.035), 0.025, 0.6, (0.005, 0.12)),
    # theta: stage 1 and REM
    ("pz_theta_share",  (0.08, 0.16, 0.13, 0.07, 0.17), 0.05, 0.4, (0.02, 0.30)),
    ("fpz_theta_share", (0.08, 0.14, 0.11, 0.06, 0.13), 0.04, 0.3, (0.02, 0.22)),
    # eyes: blinks and saccades in wake, rapid eye movements in REM, quiet in NREM
    ("eog_db",          (37.0, 30.0, 27.0, 30.0, 31.0), 4.0, 0.5, (24.0, 42.0)),
    ("eog_kurtosis",    (3.0, 1.5, 0.8, 0.3, 2.5), 2.5, 0.3, (-0.5, 8.0)),
    # EOG frequency: muscle and blinks raise it in wake; slow rolling eye movements (N1) and
    # slow waves (N3) lower it
    ("eog_mobility_hz", (5.0, 3.0, 3.5, 2.0, 3.0), 2.0, 0.3, (1.5, 9.0)),
    # EOG power beyond what frontal delta explains: eye movements (W, REM, slow ones in N1);
    # in N2/N3 the EOG mostly carries EEG slow activity
    (lin(eog_db=1.0, fpz_delta_db=-1.0), (16.0, 10.0, 4.0, 2.0, 11.0), 4.0, 0.6, (-2.0, 20.0)),
]

PRIOR = np.array([0.688, 0.056, 0.168, 0.027, 0.060])
# macro-F1 favours the small stages: use a flattened prior plus hand offsets
PRIOR_POWER = 0.5
OFFSET = np.array([1.0, -1.3, 0.0, 0.0, -0.8])

# One-sided rules: relu(sum_f a_f * x_f - threshold) times a gain per stage (W, N1, N2, N3, REM).
EXTRA = [
    # body movement: the chin envelope jumps within the epoch -> wake
    (lin(emg_max_rel_uv=1.0, emg_rel_uv=-1.0), 0.5, (1.5, 0, 0, 0, 0)),
    # very large eye movements / blinks -> wake
    (lin(eog_db=1.0), 42.0, (0.5, 0, 0, 0, 0)),
    # chin tone at the wake level of the recording: not slow-wave sleep, not REM (atonia)
    (lin(emg_rel_uv=1.0), -0.5, (0, 0, 0, -2.0, -1.5)),
    # ... and, once clearly at or above it, not stage 2 either
    (lin(emg_rel_uv=1.0), -0.3, (0, 0, -1.0, 0, 0)),
    # slow activity far above what even deep sleep gives: movement / electrode artefact -> wake
    (lin(pz_delta_db=1.0), 29.0, (1.0, 0, 0, 0, 0)),
    (lin(fpz_delta_db=1.0), 33.0, (1.0, 0, 0, 0, 0)),
    # muscle activity in the frontal EEG does not go with slow-wave sleep
    (lin(fpz_beta_db=1.0), 6.0, (0, 0, 0, -0.4, 0)),
    # nor with REM sleep (desynchronised but low-voltage EEG, atonia)
    (lin(fpz_beta_db=1.0), 7.0, (0, 0, 0, 0, -0.3)),
    # blinks (a few big deflections on the EOG) do not go with slow-wave sleep
    (lin(eog_kurtosis=1.0), 2.0, (0, 0, 0, -0.5, 0)),
]


def _coef(spec):
    return {spec: 1.0} if isinstance(spec, str) else spec


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = [classes.index(c) for c in CLASSES]
    nf = len(features)
    H = 2 * len(TABLE) + len(EXTRA)
    W0 = np.zeros((5, nf))
    b = np.zeros(5)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((5, H))
    for j, (spec, mu, sd, r, (lo, hi)) in enumerate(TABLE):
        mu = np.asarray(mu, float)
        for f, a in _coef(spec).items():
            W1[2 * j, idx[f]] = a
            W1[2 * j + 1, idx[f]] = a
        b1[2 * j] = -lo
        b1[2 * j + 1] = -hi
        for k in range(5):
            w = r * mu[k] / sd ** 2
            W2[cidx[k], 2 * j] += w
            W2[cidx[k], 2 * j + 1] -= w
            b[cidx[k]] += w * lo - r * mu[k] ** 2 / (2 * sd ** 2)
    for e, (spec, thr, gains) in enumerate(EXTRA):
        h = 2 * len(TABLE) + e
        for f, a in _coef(spec).items():
            W1[h, idx[f]] = a
        b1[h] = -thr
        for k in range(5):
            W2[cidx[k], h] = gains[k]
    for k in range(5):
        b[cidx[k]] += PRIOR_POWER * np.log(PRIOR[k]) + OFFSET[k]
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
