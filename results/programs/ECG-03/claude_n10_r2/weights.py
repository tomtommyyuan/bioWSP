import numpy as np

# Hand-written rule model for "MI statement" on a 12-lead ECG (ECGdeli median-beat measurements).
# Every hidden unit is a ReLU "evidence detector" written in mV / ms; its output weight is a
# hand-chosen evidence strength (roughly log-odds per unit). Class-0 logits are kept at zero, so
# score = logits[1].


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    n = len(features)
    units = []  # (dict feature->coef, bias, output weight)

    def unit(coefs, bias, w):
        units.append((coefs, bias, w))

    # ---------- Anterior / anteroseptal: loss of the initial r wave in V1-V3 ----------
    # In V1-V3 the main deflection is usually the negative S; Q_Amp is then the small positive r.
    # An absent r (QS) gives Q_Amp ~ 0; a q before a dominant R gives Q_Amp < 0. Both point to infarction.
    # Each rule is capped (second unit) so that a negative Q_Amp coming from an S wave before a
    # dominant R' (right bundle branch block, rsR') cannot run away.
    def nor(lead, thr, cap, w):
        unit({'Q_Amp_' + lead: -1.0}, thr, w)
        unit({'Q_Amp_' + lead: -1.0}, thr - cap, -w)

    nor('V1', 0.05, 0.15, 3.0)
    nor('V2', 0.12, 0.20, 6.0)
    nor('V3', 0.10, 0.20, 5.0)
    # A dominant positive R in V1/V2 (RBBB R') or a tall R in V3 argues against anteroseptal infarction.
    unit({'R_Amp_V1': 1.0}, -0.1, -1.0)
    unit({'R_Amp_V2': 1.0}, -0.1, -1.0)
    unit({'R_Amp_V3': 1.0}, 0.0, -0.6)

    # ---------- Pathological Q waves (or QS complexes) in leads that normally show a dominant R ----------
    # u = relu(-R - k*Q - c): with a positive R it fires when the q is deeper than ~R/k;
    # with a negative main deflection (QS / Qr) and no initial r (Q ~ 0) it fires with |R|.
    # A second unit with a larger offset and negative weight caps the contribution.
    def qwave(lead, k, c, w, cap=0.6):
        unit({'R_Amp_' + lead: -1.0, 'Q_Amp_' + lead: -k}, -c, w)
        unit({'R_Amp_' + lead: -1.0, 'Q_Amp_' + lead: -k}, -(c + cap), -w)

    qwave('aVF', 3.0, 0.10, 2.0)
    qwave('III', 3.0, 0.15, 1.0)
    qwave('II', 3.0, 0.10, 1.5)
    qwave('I', 3.0, 0.10, 1.5)
    qwave('aVL', 3.0, 0.15, 0.7)
    qwave('V4', 4.0, 0.10, 1.8)
    qwave('V5', 4.0, 0.10, 1.5)
    qwave('V6', 4.0, 0.10, 1.2)

    # QR / Qr complexes: a negative main deflection followed by a positive turning point
    # (S_Amp > 0) means a Q wave followed by an r. Capped.
    for lead, thr, w in [('aVF', 0.05, 3.0), ('III', 0.08, 2.0), ('II', 0.05, 2.0), ('I', 0.05, 2.0),
                         ('aVL', 0.08, 1.0), ('V4', 0.05, 2.0), ('V5', 0.05, 2.0), ('V6', 0.05, 2.0)]:
        unit({'S_Amp_' + lead: 1.0}, -thr, w)
        unit({'S_Amp_' + lead: 1.0}, -thr - 0.3, -w)

    # Poor R-wave progression: small R in V4 (capped).
    unit({'R_Amp_V4': -1.0}, 0.40, 1.0)
    unit({'R_Amp_V4': -1.0}, -0.50, -1.0)

    # ---------- ST elevation (beyond the usual values of each lead) ----------
    for lead, thr, w in [('V2', 0.50, 1.5), ('V3', 0.45, 1.5), ('V4', 0.30, 1.0),
                         ('II', 0.15, 1.0), ('III', 0.15, 1.5), ('aVF', 0.15, 1.5)]:
        unit({'ST_Elev_' + lead: 1.0}, -thr, 0.5 * w)
    # lateral ST elevation, pooled over neighbouring leads
    unit({'ST_Elev_I': 0.5, 'ST_Elev_aVL': 0.5}, -0.15, 0.7)
    unit({'ST_Elev_V5': 0.5, 'ST_Elev_V6': 0.5}, -0.15, 0.7)

    # ---------- T-wave inversion in leads where T is normally upright ----------
    for lead, thr, w in [('V2', 0.0, 2.0), ('V3', 0.0, 2.5), ('V4', 0.0, 2.0), ('V5', 0.0, 1.5),
                         ('V6', 0.0, 1.0), ('I', 0.0, 2.0), ('aVL', 0.05, 1.5), ('II', 0.0, 1.5),
                         ('III', 0.05, 1.5), ('aVF', 0.0, 2.0)]:
        unit({'T_Amp_' + lead: -1.0}, -thr, w)
    # Upright T in aVR
    unit({'T_Amp_aVR': 1.0}, 0.0, 1.0)


    H = len(units)
    assert H <= 64, H
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    for h, (coefs, bias, w) in enumerate(units):
        for f, c in coefs.items():
            W1[h, idx[f]] = c
        b1[h] = bias
        W2[1, h] = w

    W0 = np.zeros((2, n))
    # Small graded linear terms that order the many records where no rule fires:
    # a smaller septal r in V2/V3, lower T waves in leads where T is upright, and a smaller
    # inferior R all shift the record towards an infarction pattern.
    # A wider QRS (conduction delay, common after infarction) also counts a little.
    # Each term is centred on the training median given in TASK.md so that the bias keeps its meaning.
    lin = {'Q_Amp_V2': (-1.0, 0.26), 'Q_Amp_V3': (-1.0, 0.16),
           'T_Amp_I': (-1.0, 0.09), 'T_Amp_II': (-1.0, 0.11), 'T_Amp_aVF': (-1.0, 0.07),
           'T_Amp_V3': (-0.6, 0.28), 'T_Amp_V4': (-1.0, 0.20), 'T_Amp_V5': (-1.0, 0.13),
           'T_Amp_V6': (-1.0, 0.09),
           'R_Amp_aVF': (-0.6, 0.26), 'Q_Amp_aVF': (-0.6, -0.04),
           'QRS_Dur_Global': (0.006, 160.0),
           'Q_Amp_V1': (-0.5, 0.125), 'Q_Amp_III': (-0.3, 0.01), 'T_Amp_aVL': (-0.5, 0.02),
           'R_Amp_V3': (-0.15, -0.79), 'R_Amp_V4': (-0.2, 1.08)}
    offset = 0.0
    for f, (c, m) in lin.items():
        W0[1, idx[f]] = c
        offset -= c * m
    # The median record scores about -2.1, placing roughly a quarter of records above 0.
    b = np.array([0.0, -2.3 + offset])
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
