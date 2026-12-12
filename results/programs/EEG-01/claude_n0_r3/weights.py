"""Hand-written sleep-stage classifier (no training, no data).

Structure
---------
The hidden layer computes 13 physiologically motivated scalar "markers" z_f (each a fixed
linear combination of the inputs: a band-power ratio in dB, a share, an EMG level, ...)
and clips each one to a plausible range, using two ReLUs per marker:

    clip(z, lo, hi) = lo + relu(z - lo) - relu(z - hi)

The output layer is a hand-specified linear discriminant (Gaussian naive Bayes with one
shared spread per marker) on the clipped markers.  For every marker I wrote down, from
textbook knowledge of R&K scoring and of the Sleep-EDF montage, the value I expect a typical
epoch of each stage to have (MEANS) and a typical within-stage spread (SIGMA), plus a trust
factor g in (0, 1] that shrinks markers that are uncertain or redundant with others:

    logit_k = sum_f g_f * (mu_kf * z_f - mu_kf^2 / 2) / sigma_f^2 + prior_k

prior_k is half the log class share, a compromise between accuracy and macro-F1, which
rewards finding the rare stages.
"""
import numpy as np

CLASSES = ["W", "N1", "N2", "N3", "REM"]

# Each marker: name, linear combination of inputs, clip range, class means (W,N1,N2,N3,REM),
# shared spread, trust factor.
MARKERS = [
    # Chin EMG relative to the recording's median epoch (median ~ wake level because most
    # epochs are wake).  Tone falls with sleep, lowest in REM (atonia).
    ("emg_rel", {"emg_rel_uv": 1.0}, (-4.0, 1.2),
     (0.2, -0.6, -1.2, -1.5, -1.9), 0.8, 1.0),
    # Phasic EMG: largest second minus the epoch median (movements, arousals, twitches).
    ("emg_burst", {"emg_max_rel_uv": 1.0, "emg_rel_uv": -1.0}, (0.0, 3.0),
     (0.5, 0.4, 0.2, 0.15, 0.35), 0.4, 0.5),
    # Beta / delta power ratio in dB, weighted towards Pz-Oz (Fpz-Cz delta is inflated by
    # blinks and eye movements): a monotone "depth" index - high in wake (fast activity,
    # muscle), lowest in N3.
    ("beta_delta", {"fpz_beta_db": 0.3, "fpz_delta_db": -0.3,
                    "pz_beta_db": 0.7, "pz_delta_db": -0.7}, (-28.0, 3.0),
     (-5.4, -9.6, -13.5, -18.6, -10.3), 3.5, 1.0),
    # Occipital alpha against theta: posterior alpha rhythm of relaxed wakefulness; its
    # replacement by theta defines N1 (and REM is theta-rich too).
    ("pz_alpha_theta", {"pz_alpha_db": 1.0, "pz_theta_db": -1.0}, (-10.0, 12.0),
     (2.5, -3.0, -2.7, -3.0, -3.8), 3.0, 1.0),
    # Parietal sigma against alpha: sleep spindles (fast 12-15 Hz spindles at Pz) in N2.
    ("pz_sigma_alpha", {"pz_sigma_db": 1.0, "pz_alpha_db": -1.0}, (-14.0, 6.0),
     (-6.0, -4.0, -0.7, -1.8, -4.5), 2.5, 1.0),
    # Frontal sigma against theta: spindles vs the theta of N1 / REM (REM has no spindles).
    ("fpz_sigma_theta", {"fpz_sigma_db": 1.0, "fpz_theta_db": -1.0}, (-16.0, 2.0),
     (-4.5, -8.0, -3.5, -5.5, -9.5), 3.0, 0.7),
    # Delta against theta in dB (both channels): deep NREM is delta-dominated, N1 and REM
    # theta-rich.
    ("delta_theta", {"fpz_delta_db": 0.3, "fpz_theta_db": -0.3,
                     "pz_delta_db": 0.7, "pz_theta_db": -0.7}, (0.0, 20.0),
     (6.6, 5.1, 8.0, 12.3, 4.7), 2.0, 0.8),
    # R&K stage 3/4 criterion itself: share of the epoch in >= 75 uV, 0.5-2 Hz waves.
    # On Fpz-Cz, blinks also pass the 0.5-2 Hz filter as big waves, so it is trusted less;
    # Pz-Oz waves are smaller but far from the eyes.
    ("fpz_sws", {"fpz_slow_wave_share": 1.0}, (0.0, 0.55),
     (0.02, 0.005, 0.035, 0.22, 0.005), 0.07, 0.7),
    ("pz_sws", {"pz_slow_wave_share": 1.0}, (0.0, 0.25),
     (0.002, 0.001, 0.005, 0.04, 0.001), 0.025, 0.8),
    # EOG frequency content: fast (muscle, saccades, blinks) in wake, slow in N3 (frontal
    # delta reaches the EOG electrodes) and in the slow eye movements of N1.
    ("eog_mobility", {"eog_mobility_hz": 1.0}, (1.0, 17.0),
     (6.0, 3.8, 3.5, 2.2, 3.2), 2.5, 0.7),
    # EOG variance: eye movements in wake and REM, slow rolling eye movements in N1, delta
    # pickup in N3; quiet in N2.
    ("eog_db", {"eog_db": 1.0}, (15.0, 46.0),
     (34.0, 29.0, 25.0, 30.0, 30.0), 4.5, 0.8),
    # EOG kurtosis: isolated sharp deflections on a quiet trace (rapid eye movements, blinks).
    ("eog_kurtosis", {"eog_kurtosis": 1.0}, (-0.6, 12.0),
     (2.5, 1.0, 1.0, 0.3, 2.2), 2.5, 0.6),
    # Absolute parietal-occipital delta power: high-amplitude slow waves of N3 (Pz-Oz rather
    # than Fpz-Cz to stay clear of eye artefacts; low trust as it falls with age).
    ("pz_delta_db", {"pz_delta_db": 1.0}, (2.0, 30.0),
     (17.0, 16.0, 20.5, 25.0, 15.5), 3.0, 0.5),
]

# One-sided vetoes (capped hinges): contribution = w_k * clip(z - lo, 0, hi - lo).
# They encode "this is nearly impossible in that stage" where a Gaussian with a shared
# spread is too lenient, mainly to stop artefact-laden wake from being read as deep sleep.
VETOES = [
    # chin tone above the recording's (wake-dominated) median: not N2/N3/REM
    ("emg_awake", {"emg_rel_uv": 1.0}, -0.2, 1.0,
     (0.0, -1.0, -3.0, -4.0, -4.0)),
    # clearly fast (beta-rich) Pz-Oz EEG: not N3, hardly N2
    ("pz_fast", {"pz_beta_db": 1.0, "pz_delta_db": -1.0}, -11.0, 0.0,
     (0.0, 0.0, -0.3, -0.7, 0.0)),
    # fast EOG (muscle, blinks, saccades): not N3
    ("eog_fast", {"eog_mobility_hz": 1.0}, 3.5, 9.0,
     (0.0, 0.0, -0.2, -0.8, 0.0)),
]

# Training-split class shares from TASK.md; half the log share is used as the bias.
CLASS_SHARE = {"W": 0.688, "N1": 0.056, "N2": 0.168, "N3": 0.027, "REM": 0.060}
PRIOR_POWER = 0.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cls = {c: i for i, c in enumerate(classes)}
    order = [cls[c] for c in CLASSES]  # position of W, N1, ... in `classes`
    nf, nc, nm = len(features), len(classes), len(MARKERS)
    H = 2 * nm + 2 * len(VETOES)

    W0 = np.zeros((nc, nf))
    b = np.zeros(nc)
    W1 = np.zeros((H, nf))
    b1 = np.zeros(H)
    W2 = np.zeros((nc, H))

    for m, (name, combo, (lo, hi), means, sigma, trust) in enumerate(MARKERS):
        a = np.zeros(nf)
        for f, c in combo.items():
            a[idx[f]] = c
        # unit 2m: relu(z - lo); unit 2m+1: relu(z - hi)
        W1[2 * m] = a
        b1[2 * m] = -lo
        W1[2 * m + 1] = a
        b1[2 * m + 1] = -hi
        for k, mu in zip(order, means):
            w = trust * mu / sigma ** 2          # coefficient on clipped z
            c0 = -trust * mu ** 2 / (2 * sigma ** 2)
            W2[k, 2 * m] += w
            W2[k, 2 * m + 1] -= w
            b[k] += w * lo + c0

    for v, (name, combo, lo, hi, weights) in enumerate(VETOES):
        u = 2 * nm + 2 * v
        a = np.zeros(nf)
        for f, c in combo.items():
            a[idx[f]] = c
        W1[u], b1[u] = a, -lo          # relu(z - lo)
        W1[u + 1], b1[u + 1] = a, -hi  # relu(z - hi)
        for k, w in zip(order, weights):
            W2[k, u] += w
            W2[k, u + 1] -= w

    for k, c in zip(order, CLASSES):
        b[k] += PRIOR_POWER * np.log(CLASS_SHARE[c])

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
