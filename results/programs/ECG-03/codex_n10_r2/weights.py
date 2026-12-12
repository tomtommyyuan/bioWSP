"""Hand-specified ECG morphology scores; no learned parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    n = len(features)
    w0 = np.zeros((len(classes), n), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    mi = classes.index("mi_statement")
    b[mi] = -1.5
    rows, offsets, outputs = [], [], []

    def ramp(terms, offset, width, weight):
        """Add weight * clip((terms @ x + offset) / width, 0, 1)."""
        row = np.zeros(n, dtype=float)
        for name, value in terms.items():
            row[idx[name]] = value
        rows.extend([row, row.copy()])
        offsets.extend([offset, offset - width])
        outputs.extend([weight / width, -weight / width])

    # A negative initial turning point is a q wave when the main peak is
    # positive. With a negative main peak, a small initial positive turning
    # point and a larger terminal positive point instead suggest QS/QR.
    for lead, weight in [("II", 1.0), ("III", 0.55), ("aVF", 1.0)]:
        ramp({"Q_Amp_" + lead: -1.0, "R_Amp_" + lead: -0.15,
              "S_Amp_" + lead: 0.30}, -0.04, 0.20, weight)

    for lead, weight in [("I", 0.65), ("aVL", 0.55),
                         ("V5", 0.65), ("V6", 0.65)]:
        ramp({"Q_Amp_" + lead: -1.0, "R_Amp_" + lead: -0.22,
              "S_Amp_" + lead: 0.20}, -0.05, 0.20, weight)

    for lead, weight in [("V1", 0.45), ("V2", 1.0),
                         ("V3", 1.1), ("V4", 0.80)]:
        ramp({"Q_Amp_" + lead: -1.0, "R_Amp_" + lead: -0.08,
              "S_Amp_" + lead: 0.20}, -0.025, 0.18, weight)

    # Failure of the dominant precordial deflection to turn positive is
    # supporting evidence, especially beyond the normal transition zone.
    for lead, offset, width, weight in [("V4", -0.10, 1.0, 0.50),
                                        ("V5", -0.10, 0.8, 0.35)]:
        ramp({"R_Amp_" + lead: -1.0}, offset, width, weight)

    # The initial positive force is usually Q when the main deflection
    # is negative, and R otherwise. Two bounded terms reward small
    # initial forces while cancelling that reward for an upright R.
    for lead, threshold, weight in [("II", 0.12, 0.90),
                                    ("aVF", 0.12, 0.90),
                                    ("V2", 0.20, 1.10),
                                    ("V3", 0.30, 1.10),
                                    ("V4", 0.40, 0.60)]:
        ramp({"Q_Amp_" + lead: -1.0}, threshold, threshold, weight)
        ramp({"R_Amp_" + lead: 1.0}, 0.0, threshold, -weight)

    repolarization_weight = 1.0
    # Regional T inversion is less specific than loss of initial forces.
    for leads, threshold, width, weight in [
        (["II", "aVF"], 0.0, 0.25, 0.35),
        (["I", "aVL"], 0.0, 0.25, 0.25),
        (["V2", "V3", "V4"], 0.0, 0.65, 0.45),
        (["V5", "V6"], 0.0, 0.50, 0.25),
    ]:
        ramp({"T_Amp_" + lead: -1.0 for lead in leads},
             threshold, width, weight * repolarization_weight)

    # ST fits have a substantial normal precordial offset in ECGdeli;
    # use conservative regional thresholds and modest contributions.
    ramp({"ST_Elev_II": 0.5, "ST_Elev_aVF": 0.5,
          "ST_Elev_aVL": -0.5}, -0.10, 0.30, 0.35 * repolarization_weight)
    ramp({"ST_Elev_V2": 0.5, "ST_Elev_V3": 0.5,
          "ST_Elev_V4": 0.5}, -0.65, 0.60, 0.25 * repolarization_weight)
    ramp({"ST_Elev_I": 0.5, "ST_Elev_aVL": 0.5,
          "ST_Elev_V5": 0.5, "ST_Elev_V6": 0.5},
         -0.25, 0.50, 0.25 * repolarization_weight)
    ramp({"ST_Elev_V4": -0.5, "ST_Elev_V5": -0.5,
          "ST_Elev_V6": -0.5}, -0.20, 0.50, 0.15 * repolarization_weight)

    # Wide QRS complexes generate false infarct morphology, so apply only
    # a small attenuation above this toolbox's normal duration range.
    ramp({"QRS_Dur_Global": 1.0}, -180.0, 50.0, -0.30)

    w1 = np.asarray(rows, dtype=float)
    w2 = np.zeros((len(classes), len(rows)), dtype=float)
    w2[mi] = outputs
    return {"W0": w0, "b": b, "W1": w1,
            "b1": np.asarray(offsets, dtype=float), "W2": w2}
