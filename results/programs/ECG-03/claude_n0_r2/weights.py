"""Hand-written MI-statement scorer from ECGdeli median-beat measurements (PTB-XL+).

score = logit[1] - logit[0].  All evidence is put on the mi_statement row; the
no_mi row is zero.  Each hidden unit is a clinically motivated "finding"
(pathological Q wave, QS complex, loss of septal r, ST elevation, T inversion)
expressed as relu(linear combination - threshold), weighted by how strongly
that finding points to an infarction report.

Sign conventions (see TASK.md): R_Amp_L is the main QRS deflection with its
sign; Q_Amp_L / S_Amp_L are the turning points before / after it.  So
  * in a lead with an upright QRS (R>0), Q_Amp<0 is a q wave;
  * in a lead with a negative QRS (rS / QS, R<0), Q_Amp>0 is the initial r
    wave, and Q_Amp ~ 0 means there is no r wave (QS complex).
"""
import numpy as np


INFERIOR = ["II", "III", "aVF"]
LATERAL = ["I", "aVL", "V5", "V6"]


def _units():
    """List of (output weight, {feature: coefficient}, bias) for hidden units."""
    U = []

    # ---- 1. Pathological q wave in leads whose QRS is normally upright ----
    # relu(-Q - 0.2*R - t): q deeper than ~1/5 of the R wave (and than t mV).
    qwave = {  # lead: (threshold mV, weight per mV)
        "II": (0.06, 5.0),
        "aVF": (0.05, 6.0),
        "III": (0.12, 3.0),   # small q in III is common normally
        "I": (0.06, 5.0),
        "aVL": (0.12, 2.5),   # q in aVL is common with horizontal axis
        "V4": (0.06, 6.0),
        "V5": (0.08, 5.0),
        "V6": (0.08, 4.0),
    }
    for L, (t, w) in qwave.items():
        U.append((w, {f"Q_Amp_{L}": -1.0, f"R_Amp_{L}": -0.2}, -t))

    # ---- 2. QS complex (negative main deflection with no initial r) ----
    # relu(-R - 3*Q - t): a negative QRS whose preceding r wave is tiny.
    # rS complexes (e.g. left anterior fascicular block in II/aVF) are
    # suppressed by the -3*Q term since their initial r is positive.
    qs = {
        "II": (0.10, 3.0),
        "aVF": (0.10, 3.0),
        "III": (0.25, 1.5),
        "I": (0.10, 3.0),
        "aVL": (0.20, 1.5),
        "V4": (0.10, 3.0),
        "V5": (0.10, 3.0),
        "V6": (0.10, 2.5),
    }
    for L, (t, w) in qs.items():
        U.append((w, {f"R_Amp_{L}": -1.0, f"Q_Amp_{L}": -3.0}, -t))

    # ---- 3. Loss of septal / anterior r wave in V1-V3 (anteroseptal MI) ----
    # Normally rS: Q_Amp (the r) > 0.  QS -> Q_Amp ~ 0; qR -> Q_Amp < 0.
    # relu(t - Q - k*R): k*R keeps an upright normal V3 with a tiny q quiet.
    septal = {  # lead: (t, k, weight per mV)
        "V1": (0.02, 0.0, 5.0),   # QS in V1 alone is often normal
        "V2": (0.06, 0.05, 11.0),
        "V3": (0.03, 0.08, 10.0),
    }
    for L, (t, k, w) in septal.items():
        U.append((w, {f"Q_Amp_{L}": -1.0, f"R_Amp_{L}": -k}, t))

    # ---- 4. Poor R-wave progression: V4 still dominated by S ----
    U.append((1.2, {"R_Amp_V4": -1.0}, -0.3))
    U.append((0.8, {"R_Amp_V5": -1.0}, -0.1))

    # ---- 5. ST elevation in a territory (acute / aneurysmal MI) ----
    # Toolbox ST values run high in V1-V3, so thresholds are above medians.
    st_elev = {
        "V1": (0.50, 0.8), "V2": (0.50, 1.5), "V3": (0.45, 1.8),
        "V4": (0.30, 1.8), "V5": (0.15, 1.2), "V6": (0.12, 1.0),
        "I": (0.12, 1.0), "aVL": (0.15, 0.8),
        "II": (0.10, 1.2), "III": (0.10, 1.2), "aVF": (0.10, 1.4),
    }
    for L, (t, w) in st_elev.items():
        U.append((w, {f"ST_Elev_{L}": 1.0}, -t))
    # Reciprocal ST depression in V1-V3 (posterior MI)
    U.append((1.0, {"ST_Elev_V2": -1.0}, -0.15))
    U.append((0.8, {"ST_Elev_V3": -1.0}, -0.15))

    # ---- 6. T wave inversion (evolving / old infarct, ischaemia) ----
    t_inv = {  # lead: (threshold, weight per mV)
        "V2": (0.0, 4.0), "V3": (0.0, 5.0), "V4": (0.0, 5.0),
        "V5": (0.02, 3.5), "V6": (0.02, 3.0),
        "I": (0.02, 3.5), "aVL": (0.08, 2.0),
        "II": (0.02, 3.0), "III": (0.08, 2.0), "aVF": (0.02, 3.5),
    }
    for L, (t, w) in t_inv.items():
        U.append((w, {f"T_Amp_{L}": -1.0}, -t))

    # ---- 7. Posterior MI: dominant R in V1/V2 with upright T ----
    U.append((1.0, {"R_Amp_V1": 1.0}, -0.1))

    # ---- 8. Left axis deviation (inferior MI / LAFB) ----
    U.append((0.3, {"HA__Global": -1.0}, 1.5))

    # ---- 9. Very wide QRS (LBBB-like): mimics anterior QS, ST elevation and
    # lateral T inversion without infarction -> damp the score.
    U.append((-1.0, {"QRS_Dur_Global": 1.0 / 30.0}, -180.0 / 30.0))

    return U


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    pos = ci["mi_statement"]
    n = len(features)

    units = _units()
    H = len(units)
    assert 1 <= H <= 64, H

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))

    for h, (w, coefs, bias) in enumerate(units):
        for f, c in coefs.items():
            W1[h, idx[f]] += c
        b1[h] = bias
        W2[pos, h] = w

    # Small linear terms: longer QT (repolarisation abnormality) mildly
    # favours an MI report; bias sets a typical normal ECG well below 0.
    W0[pos, idx["QT_IntFramingham_Global"]] = 0.004
    b[pos] = -1.6 - 0.004 * 530.0

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
