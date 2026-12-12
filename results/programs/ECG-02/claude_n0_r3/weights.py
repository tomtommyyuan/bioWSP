import numpy as np

# Hand-set AF detector. Every hidden unit pair forms a clipped ramp ("soft threshold")
# on a linear combination of the raw features; the AF score is a weighted sum of these
# bounded pieces of evidence, so no single outlying feature can dominate the ranking.


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    nf = len(features)
    rows, b1, w2 = [], [], []

    def vec(**coef):
        v = np.zeros(nf)
        for k, c in coef.items():
            v[idx[k]] = c
        return v

    def ramp(v, lo, hi, weight):
        """Adds weight * clip((v.x - lo)/(hi - lo), 0, 1). If lo > hi the ramp decreases."""
        if lo > hi:
            v, lo, hi = -v, -lo, -hi
        s = weight / (hi - lo)
        rows.append(v.copy()); b1.append(-lo); w2.append(s)
        rows.append(v.copy()); b1.append(-hi); w2.append(-s)

    # --- Irregularity of the ventricular response (AF: "irregularly irregular") ---
    # beat-to-beat variability relative to the heart rate
    ramp(vec(rmssd_norm=1.0), 0.05, 0.20, 1.4)
    # share of successive differences > 50 ms
    ramp(vec(pnn50=1.0), 0.15, 0.60, 1.0)
    # robust spread: MAD relative to median RR (isolated ectopics hardly move it,
    # AF raises it to ~8-15% of the median RR); mad - k*median is linear
    ramp(vec(rr_mad_ms=1.0, rr_median_ms=-0.02), 0.0, 0.06 * 750, 1.4)
    # global dispersion relative to the rate
    ramp(vec(rr_cv=1.0), 0.04, 0.15, 0.6)
    # RR histogram entropy (spread over many 50 ms bins)
    ramp(vec(rr_entropy_bits=1.0), 1.3, 2.7, 0.8)
    # turning-point ratio: random sequences ~2/3; smooth sinus variation lower
    ramp(vec(rr_tpr=1.0), 0.42, 0.58, 0.5)
    # very high TPR = alternating pattern (bigeminy), not AF
    ramp(vec(rr_tpr=1.0), 0.80, 0.93, -1.2)

    # --- Atrial activity before each beat (AF: no consistent P wave) ---
    # consistency of the pre-beat window across beats: high with P waves
    ramp(vec(p_corr_mean=1.0), 0.75, 0.25, 1.3)
    # amplitude of the beat-averaged pre-beat window: f-waves average out
    ramp(vec(p_avg_ptp_mv=1.0), 0.10, 0.03, 0.5)

    # --- Conjunction: irregular AND no P wave ---
    ramp(vec(rmssd_norm=1.0 / 0.15, p_corr_mean=-1.0 / 0.4), 0.3, 1.3, 0.8)

    # --- Rate and signal-quality context ---
    # AF in this population usually runs faster than sinus rhythm
    ramp(vec(rr_mean_ms=1.0), 950.0, 650.0, 0.4)
    # implausibly many detections in 30 s -> noise / artefact
    ramp(vec(n_beats=1.0), 78.0, 100.0, -2.5)
    # very few detections / very long mean RR -> lost signal or pauses
    ramp(vec(n_beats=1.0), 22.0, 12.0, -1.5)
    ramp(vec(rr_mean_ms=1.0), 1300.0, 1800.0, -2.0)
    # very large pre-beat deflection -> baseline wander / artefact rather than a P wave
    ramp(vec(p_avg_ptp_mv=1.0), 0.28, 0.6, -0.6)

    W1 = np.array(rows, dtype=float)
    b1 = np.array(b1, dtype=float)
    W2 = np.zeros((2, len(rows)))
    W2[1] = np.array(w2)

    W0 = np.zeros((2, nf))
    b = np.zeros(2)
    # threshold: total evidence max ~ 9.7 positive; AF windows typically reach >5,
    # sinus windows usually <2.5; cut in between.
    b[1] = -4.2
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
