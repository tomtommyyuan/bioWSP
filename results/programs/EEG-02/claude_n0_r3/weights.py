import numpy as np

# Hand-set seizure detector for 4 s windows of CHB-MIT scalp EEG.
# score = logits[1] - logits[0]; all evidence is placed on the ictal logit.
#
# Core idea: an ictal window is a sustained, widespread (many-channel), rhythmic
# rise of activity in the theta/alpha/beta range relative to the file's own
# baseline -> large *_mean_rel_db for line length, theta, alpha; lower spectral
# entropy and Hjorth complexity (more regular signal). The hidden units remove
# the commonest look-alikes of the monitoring stream:
#   muscle (gamma rise, high mobility), slow eye/movement artefacts and sleep slow
#   waves (delta rise without theta / line-length rise, very low mobility),
#   focal electrode pops (max >> mean), and gross artefacts far beyond seizure
#   amplitudes (saturation).

LINEAR = {
    # relative-to-file amplitude / power (dB)
    "line_length_mean_rel_db": 0.30,
    "line_length_max_rel_db": 0.08,
    "rms_mean_rel_db": 0.08,
    "delta_mean_rel_db": 0.05,
    "delta_max_rel_db": -0.08,
    "theta_mean_rel_db": 0.30,
    "theta_max_rel_db": 0.10,
    "alpha_mean_rel_db": 0.20,
    "alpha_max_rel_db": 0.05,
    "beta_mean_rel_db": 0.12,
    "beta_max_rel_db": 0.00,
    "gamma_mean_rel_db": -0.10,
    "gamma_max_rel_db": -0.05,
    # absolute level: seizures are high-amplitude, but patients differ -> small
    "line_length_mean_db": 0.03,
    "theta_mean_db": 0.03,
    # regularity
    "entropy_mean": -8.0,
    "entropy_min": -2.0,
    "complexity_mean": -0.30,
}

# hidden units: (weights dict, bias, output weight on the ictal logit)
HIDDEN = [
    # muscle: high Hjorth mobility
    ({"mobility_mean_hz": 1.0}, -14.0, -0.30),
    # muscle: strong gamma rise beyond what seizures usually carry
    ({"gamma_mean_rel_db": 1.0}, -6.0, -0.20),
    # muscle: gamma rising clearly more than beta
    ({"gamma_mean_rel_db": 1.0, "beta_mean_rel_db": -1.0}, -3.0, -0.15),
    # slow artefact / slow-wave sleep: delta rise without theta rise
    ({"delta_mean_rel_db": 1.0, "theta_mean_rel_db": -1.0}, -1.5, -0.30),
    # slow artefact: amplitude (rms) rises far more than line length
    ({"rms_mean_rel_db": 1.0, "line_length_mean_rel_db": -1.0}, -3.0, -0.25),
    # very low mobility: eye movements, drift
    ({"mobility_mean_hz": -1.0}, 3.5, -0.50),
    # focal artefact (electrode pop / single bad channel): max >> mean
    ({"line_length_max_rel_db": 1.0, "line_length_mean_rel_db": -1.0}, -6.0, -0.25),
    ({"delta_max_rel_db": 1.0, "delta_mean_rel_db": -1.0}, -7.0, -0.20),
    # saturation: rises far beyond seizure amplitudes are gross artefacts
    # (the slope beyond the knee cancels the linear evidence: flat plateau then decline)
    ({"line_length_mean_rel_db": 1.0}, -12.0, -1.20),
    ({"rms_mean_rel_db": 1.0}, -12.0, -0.40),
    # posterior alpha of relaxed wakefulness / eyes closed: alpha up without theta
    ({"alpha_mean_rel_db": 1.0, "theta_mean_rel_db": -1.0}, -2.0, -0.30),
    # boost: theta and line length rising together (min-like interaction)
    ({"theta_mean_rel_db": 0.5, "line_length_mean_rel_db": 0.5,
      "alpha_mean_rel_db": 0.3, "entropy_mean": -10.0}, 5.0, 0.20),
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
    # centre the score roughly so that ordinary background is negative
    b[k] = 8.0 * 0.70 + 2.0 * 0.55 + 0.30 * 2.0 - 0.03 * 68.0 - 0.03 * 20.0 - 3.0

    H = len(HIDDEN)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for j, (ws, bias, out) in enumerate(HIDDEN):
        for f, w in ws.items():
            W1[j, idx[f]] = w
        b1[j] = bias
        W2[k, j] = out

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
