"""Hand-written sleep-stage classifier (no training, no data).

Structure: a small additive Bayes-like model ("GAM").
  * 8 composite measures are formed as fixed linear combinations of the inputs
    (mostly dB differences = log power ratios, which do not depend on the
    overall EEG amplitude of a person).
  * For every composite and every stage I write down, from sleep physiology /
    R&K scoring rules, what the composite typically looks like in that stage
    (a mean and spread, or a small table of log-densities).
  * The hidden ReLU layer turns each composite into a piecewise-linear
    function (knots below); W2 holds, for every stage, the slopes of its
    hand-written log-likelihood curve, flat outside the knot range so that a
    single extreme (artefact) value cannot dominate.
  * logit = sum over composites of weight_k * loglik_stage(composite_k)
            + prior term.
"""
import numpy as np

CLASSES = ["W", "N1", "N2", "N3", "REM"]
BANDS = ["delta", "theta", "alpha", "sigma", "beta"]


def _huber_ll(z, mu, sd):
    """log-likelihood of a Gaussian with Huber (linear) tails beyond 2 sd."""
    u = np.abs((z - mu) / sd)
    pen = np.where(u <= 2.0, 0.5 * u * u, 2.0 * u - 2.0)
    return -np.log(sd) - pen


def _composites(idx, nfeat):
    """Fixed linear combinations of the inputs. Returns dict name -> (vec, const)."""
    def v(**coef):
        w = np.zeros(nfeat)
        for k, c in coef.items():
            w[idx[k]] += c
        return w

    comp = {}
    # chin EMG relative to the recording (wake level ~ 0, sleep below, REM lowest)
    comp["emg"] = v(emg_rel_uv=0.8, emg_max_rel_uv=0.2)
    # EEG slowing: delta over beta power, both channels (dB)
    comp["slow"] = v(fpz_delta_db=0.5, fpz_beta_db=-0.5, pz_delta_db=0.5, pz_beta_db=-0.5)
    # slow waves >= 75 uV (R&K stage 3/4 criterion)
    comp["sws"] = v(fpz_slow_wave_share=1.0, pz_slow_wave_share=1.0)
    # spindle prominence: sigma above its neighbours alpha and beta (dB), both channels
    comp["spin"] = v(fpz_sigma_db=0.5, fpz_alpha_db=-0.25, fpz_beta_db=-0.25,
                     pz_sigma_db=0.5, pz_alpha_db=-0.25, pz_beta_db=-0.25)
    # occipital alpha prominence (relaxed wake with eyes closed)
    comp["alpha"] = v(pz_alpha_db=1.0, pz_theta_db=-0.5, pz_sigma_db=-0.5)
    # theta prominence (N1 and REM), both channels
    comp["theta"] = v(fpz_theta_db=0.5, fpz_delta_db=-0.25, fpz_alpha_db=-0.25,
                      pz_theta_db=0.5, pz_delta_db=-0.25, pz_alpha_db=-0.25)
    # eye-movement activity: horizontal EOG power above frontal EEG delta power
    comp["eog"] = v(eog_db=1.0, fpz_delta_db=-1.0)
    # EOG kurtosis: bursts of rapid eye movements / blinks on a quiet trace
    comp["kurt"] = v(eog_kurtosis=1.0)
    return comp


# knots of each composite, and per-stage curve (Gaussian spec or table of log-densities)
SPEC = {
    # name: (weight, knots, {class: (mu, sd)} or {class: [values at knots]})
    "emg": (1.0, [-3.5, -2.5, -1.7, -1.1, -0.6, -0.2, 0.3, 1.0],
            {"W": (0.0, 0.7), "N1": (-0.6, 0.8), "N2": (-1.2, 0.9),
             "N3": (-1.4, 1.0), "REM": (-1.7, 1.0)}),
    "slow": (0.7, [0.0, 4.0, 8.0, 11.0, 14.0, 17.0, 22.0],
             {"W": (4.5, 5.0), "N1": (8.7, 3.5), "N2": (14.0, 3.0),
              "N3": (19.0, 3.0), "REM": (9.2, 3.5)}),
    "sws": (1.0, [0.0, 0.05, 0.10, 0.20, 0.30, 0.45, 0.65],
            {"W":   np.log([0.88, 0.06, 0.025, 0.008, 0.004, 0.002, 0.001]),
             "N1":  np.log([0.92, 0.05, 0.015, 0.003, 0.001, 0.0005, 0.0003]),
             "N2":  np.log([0.55, 0.25, 0.10, 0.025, 0.006, 0.001, 0.0003]),
             "N3":  np.log([0.01, 0.03, 0.07, 0.13, 0.13, 0.10, 0.05]),
             "REM": np.log([0.92, 0.05, 0.015, 0.003, 0.001, 0.0005, 0.0003])}),
    "spin": (0.7, [-9.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0],
             {"W": (-5.0, 2.5), "N1": (-3.2, 2.0), "N2": (0.6, 2.0),
              "N3": (-0.7, 2.0), "REM": (-3.3, 2.0)}),
    "alpha": (0.6, [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 9.0],
              {"W": (3.0, 3.0), "N1": (-0.5, 2.0), "N2": (-1.6, 2.0),
               "N3": (-0.8, 2.0), "REM": (0.3, 2.0)}),
    "theta": (0.6, [-7.0, -5.0, -3.5, -2.0, -1.0, 0.0, 2.0],
              {"W": (-3.4, 2.0), "N1": (-0.6, 1.8), "N2": (-1.8, 1.6),
               "N3": (-4.1, 1.8), "REM": (-0.8, 1.8)}),
    "eog": (0.7, [-6.0, -2.0, 2.0, 6.0, 10.0, 14.0, 20.0],
            {"W": (13.0, 5.0), "N1": (9.0, 4.5), "N2": (2.0, 3.5),
             "N3": (-1.0, 3.5), "REM": (10.0, 4.5)}),
    "kurt": (0.4, [-0.5, 0.5, 1.5, 3.0, 5.0, 8.0, 12.0],
             {"W":   [-2.2, -1.6, -1.5, -1.7, -2.2, -2.8, -3.5],
              "N1":  [-1.6, -1.0, -1.4, -2.2, -3.0, -3.8, -4.5],
              "N2":  [-1.5, -0.9, -1.3, -2.2, -3.2, -4.2, -5.0],
              "N3":  [-0.9, -0.8, -1.8, -3.2, -4.5, -5.5, -6.5],
              "REM": [-2.4, -1.8, -1.5, -1.5, -1.8, -2.4, -3.2]}),
}

# training-split class shares (TASK.md); flattened with an exponent < 1 because
# macro-F1 rewards predicting the rare stages more often than the Bayes rule would
SHARES = {"W": 0.688, "N1": 0.056, "N2": 0.168, "N3": 0.027, "REM": 0.060}
PRIOR_EXP = 0.5


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cix = {c: i for i, c in enumerate(classes)}
    nf, nc = len(features), len(classes)
    comp = _composites(idx, nf)

    W1, b1, W2cols = [], [], []
    b = np.zeros(nc)
    for name, (wt, knots, curves) in SPEC.items():
        t = np.asarray(knots, float)
        vals = np.zeros((nc, len(t)))
        for c, spec in curves.items():
            if isinstance(spec, tuple):
                vals[cix[c]] = _huber_ll(t, spec[0], spec[1])
            else:
                vals[cix[c]] = np.asarray(spec, float)
        vals *= wt
        slopes = np.diff(vals, axis=1) / np.diff(t)[None, :]      # (nc, m-1)
        d = np.zeros((nc, len(t)))
        d[:, 0] = slopes[:, 0]
        d[:, 1:-1] = slopes[:, 1:] - slopes[:, :-1]
        d[:, -1] = -slopes[:, -1]                                   # flat beyond last knot
        b += vals[:, 0]                                             # flat below first knot
        for j, tj in enumerate(t):
            W1.append(comp[name])
            b1.append(-tj)
            W2cols.append(d[:, j])

    # flat (disconnected) EEG gives -40 dB: such epochs are treated as wake
    for ch in ("fpz", "pz"):
        w = np.zeros(nf)
        w[idx[ch + "_delta_db"]] = -1.0
        W1.append(w)
        b1.append(-5.0)               # active only when delta power < -5 dB (real data >= ~10)
        col = np.zeros(nc)
        col[cix["W"]] = 1.0           # +35 for a flat channel
        W2cols.append(col)

    for c, s in SHARES.items():
        b[cix[c]] += PRIOR_EXP * np.log(s)

    W1 = np.array(W1)
    b1 = np.array(b1)
    W2 = np.array(W2cols).T
    W0 = np.zeros((nc, nf))
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
