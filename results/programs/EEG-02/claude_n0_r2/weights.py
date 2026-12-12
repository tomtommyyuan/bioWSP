import numpy as np

# Hand-set seizure detector (no fitting). Score = logit[ictal] - logit[non_ictal];
# everything is placed on the ictal logit, the non_ictal logit is 0.

# Linear part: evidence that the window departs from its own file's baseline in
# the way an evolving rhythmic seizure does (more line length, more theta/alpha/
# beta power across many channels), and that its spectrum is more ordered.
LINEAR = {
    "line_length_mean_rel_db": 0.35,
    "line_length_max_rel_db": 0.05,
    "rms_mean_rel_db": 0.10,
    "delta_mean_rel_db": 0.05,
    "theta_mean_rel_db": 0.25,
    "theta_max_rel_db": 0.05,
    "alpha_mean_rel_db": 0.20,
    "beta_mean_rel_db": 0.15,
    "entropy_mean": -5.0,      # rhythmic discharge -> lower spectral entropy
    "entropy_min": -1.0,
    "complexity_mean": -0.30,  # rhythmic discharge -> smoother waveform
}
BIAS = -3.0

# Hidden ReLU units: (input weights, unit bias, output weight on the score).
HIDDEN = [
    # conjunction: line length AND theta both raised across channels
    ({"line_length_mean_rel_db": 0.5, "theta_mean_rel_db": 0.5}, -3.0, 0.30),
    # conjunction: broad rise of the rhythmic bands together
    ({"theta_mean_rel_db": 0.4, "alpha_mean_rel_db": 0.3, "beta_mean_rel_db": 0.3}, -4.0, 0.20),
    # saturation: beyond ~12 dB above baseline, extra line length is more often artefact
    ({"line_length_mean_rel_db": 1.0}, -12.0, -0.30),
    ({"theta_mean_rel_db": 1.0}, -14.0, -0.20),
    # muscle artefact: gamma rising well beyond beta
    ({"gamma_mean_rel_db": 1.0, "beta_mean_rel_db": -1.0}, -3.0, -0.30),
    ({"gamma_mean_rel_db": 1.0}, -8.0, -0.15),
    # muscle / noise: very high mobility
    ({"mobility_mean_hz": 1.0}, -15.0, -0.12),
    # slow-only rise (sleep slow waves, eye movements) without theta
    ({"delta_mean_rel_db": 1.0, "theta_mean_rel_db": -1.0}, -3.0, -0.20),
    # single-channel pop / bad electrode: max far above mean
    ({"rms_max_rel_db": 1.0, "rms_mean_rel_db": -1.0}, -8.0, -0.20),
    ({"line_length_max_db": 1.0, "line_length_mean_db": -1.0}, -12.0, -0.15),
    # absurd absolute amplitude (> ~400 uV RMS): artefact
    ({"rms_max_db": 1.0}, -52.0, -0.30),
    # flat / disconnected recording
    ({"line_length_mean_db": -1.0}, 45.0, -0.50),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    n = len(features)
    k = ci["ictal"]

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    for f, w in LINEAR.items():
        W0[k, idx[f]] = w
    b[k] = BIAS

    H = len(HIDDEN)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (ins, bias, out) in enumerate(HIDDEN):
        for f, w in ins.items():
            W1[h, idx[f]] = w
        b1[h] = bias
        W2[k, h] = out

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
