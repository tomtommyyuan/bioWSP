import numpy as np

# Hand-set seizure detector for 4-s windows of CHB-MIT scalp EEG.
# Score = logit(ictal) - logit(non_ictal); only row 1 carries weights, row 0 is zero.
#
# Ideas (all from EEG knowledge, no data):
#  * Ictal windows are much larger than the same file's background (line length, theta/alpha/beta power rise
#    by several dB over the file median) -> the *_rel_db features carry most weight; they transfer across
#    patients, whereas absolute levels depend on age, skull and electrodes.
#  * The ictal discharge is a rhythm, mostly 3-12 Hz: theta and alpha rise most; spectral entropy and Hjorth
#    complexity fall.
#  * The main false alarms are artefacts and sleep:
#      - movement / eye / sleep slow waves: delta rises far more than theta;
#      - muscle (chewing, arousal): gamma rises more than beta, mobility very high;
#      - electrode pops: one channel (max) jumps while the channel mean barely moves;
#      - saturation / disconnection: absurdly large values.
#    These are penalised with ReLU hidden units that only fire beyond the plausible ictal range.
#  * Ictal activity usually involves many channels, so channel means are weighted more than maxima.


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    ci = {c: i for i, c in enumerate(classes)}
    ICT = ci["ictal"]

    w = np.zeros(n)

    def setw(name, val):
        w[idx[name]] += val

    # --- relative amplitude / band power (dB above the file's median window) ---
    setw("line_length_mean_rel_db", 0.18)
    setw("line_length_max_rel_db", 0.04)
    setw("rms_mean_rel_db", 0.04)
    setw("rms_max_rel_db", 0.01)
    setw("delta_mean_rel_db", 0.04)
    setw("delta_max_rel_db", 0.00)
    setw("theta_mean_rel_db", 0.22)
    setw("theta_max_rel_db", 0.05)
    setw("alpha_mean_rel_db", 0.14)
    setw("alpha_max_rel_db", 0.03)
    setw("beta_mean_rel_db", 0.08)
    setw("beta_max_rel_db", 0.02)
    setw("gamma_mean_rel_db", -0.08)
    setw("gamma_max_rel_db", -0.02)

    # --- small use of absolute level (seizures in children are high-voltage) ---
    setw("line_length_mean_db", 0.02)
    setw("theta_mean_db", 0.02)

    # --- rhythmicity ---
    setw("entropy_mean", -6.0)
    setw("entropy_min", -2.0)
    setw("complexity_mean", -0.30)
    setw("complexity_min", -0.20)

    # centre the shape features on typical background values so that b sets the operating point
    centre = (-6.0 * 0.70 - 2.0 * 0.52 - 0.30 * 2.3 - 0.20 * 1.6
              + 0.02 * 66.0 + 0.02 * 20.0)
    bias_ict = -centre - 4.5

    # --- hidden ReLU units: artefact / implausibility penalties ---
    units = []  # (dict of input weights, bias, output weight to ictal logit)
    # 1) saturate the amplitude evidence far beyond the ictal range (> +14 dB line length)
    units.append(({"line_length_mean_rel_db": 1.0}, -14.0, -0.15))
    units.append(({"theta_mean_rel_db": 1.0}, -14.0, -0.15))
    # 2) delta-dominated rise (movement, eye, sleep slow waves)
    units.append(({"delta_mean_rel_db": 1.0, "theta_mean_rel_db": -1.0}, -3.0, -0.30))
    units.append(({"delta_max_rel_db": 1.0, "theta_max_rel_db": -1.0}, -5.0, -0.15))
    # amplitude rise carried by slow waves only (rms grows much more than line length)
    units.append(({"rms_mean_rel_db": 1.0, "line_length_mean_rel_db": -1.0}, -3.0, -0.30))
    # 3) muscle: gamma rising beyond beta, very fast mobility
    units.append(({"gamma_mean_rel_db": 1.0, "beta_mean_rel_db": -1.0}, -3.0, -0.25))
    units.append(({"mobility_mean_hz": 1.0}, -16.0, -0.15))
    units.append(({"gamma_mean_rel_db": 1.0}, -12.0, -0.10))
    # 4) single-channel jump (electrode pop / loose lead)
    units.append(({"line_length_max_rel_db": 1.0, "line_length_mean_rel_db": -1.0}, -8.0, -0.20))
    units.append(({"rms_max_rel_db": 1.0, "rms_mean_rel_db": -1.0}, -8.0, -0.20))
    # 5) absurd absolute amplitude (saturation, huge slow artefact)
    units.append(({"delta_max_db": 1.0}, -50.0, -0.15))
    units.append(({"rms_max_db": 1.0}, -50.0, -0.15))
    # 6) very slow mobility (DC drift / sweat) and dead windows
    units.append(({"mobility_mean_hz": -1.0}, 2.5, -0.8))
    # 7) soft AND: amplitude rise together with a rhythmic (low-entropy) spectrum
    units.append(({"line_length_mean_rel_db": 0.5, "theta_mean_rel_db": 0.5, "entropy_mean": -20.0},
                  -4.0 + 20.0 * 0.70, 0.10))

    H = len(units)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for k, (ws, bb, out) in enumerate(units):
        for name, v in ws.items():
            W1[k, idx[name]] = v
        b1[k] = bb
        W2[ICT, k] = out

    W0 = np.zeros((2, n))
    W0[ICT] = w
    b = np.zeros(2)
    b[ICT] = bias_ict

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
