"""Hand-specified antepartum risk score; no learned parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("ventilated_over_6h")
    n = len(features)
    W0 = np.zeros((2, n), dtype=float)
    b = np.zeros(2, dtype=float)
    b[positive] = -4.2
    hidden, offsets, effects = [], [], []

    def hinge(name, threshold, slope, direction=1.0):
        row = np.zeros(n)
        row[idx[name]] = direction
        # Missing imputed measurements do not activate risk hinges.
        missing = "missing__" + name
        if missing in idx:
            row[idx[missing]] = -100.0
        hidden.append(row)
        offsets.append(-direction * threshold)
        effects.append(slope)

    def ramp(name, low, high, total):
        hinge(name, low, total / (high - low))
        hinge(name, high, -total / (high - low))

    # Binary indicators are standardized; these are log-risk differences
    # between the stated negative and positive values, not per-SD risks.
    W0[positive, idx["RF_PDIAB"]] = 1.0 / 9.48
    W0[positive, idx["RF_PHYPE"]] = 1.3 / 5.97

    # Incomplete antepartum records can accompany limited prenatal care.
    W0[positive, idx["missing__BMI"]] = 0.50
    for name in ("PRIORLIVE", "PRIORDEAD", "PRIORTERM"):
        W0[positive, idx["missing__" + name]] = 0.15
    for name in ("RF_PDIAB", "RF_PHYPE"):
        W0[positive, idx["missing__" + name]] = 0.25

    # Low BMI and increasing obesity can raise preterm/respiratory risk.
    hinge("BMI", -1.25, 0.25, direction=-1.0)
    ramp("BMI", 0.0, 3.0, 0.48)

    # Prior losses matter most when moving from none to any; cap counts.
    ramp("PRIORDEAD", -0.08, 5.82, 0.80)
    ramp("PRIORDEAD", 5.82, 11.72, 0.30)
    ramp("PRIORTERM", -0.48, 0.97, 0.30)
    ramp("PRIORTERM", 0.97, 3.87, 0.30)

    # A loss history without comparable successful births can indicate
    # recurrent reproductive risk. Cap each extra penalty at 0.20.
    for name, zero, unit in (("PRIORDEAD", -0.08, 5.90),
                             ("PRIORTERM", -0.48, 1.45)):
        row = np.zeros(n)
        row[idx[name]] = 1.0 / unit
        row[idx["PRIORLIVE"]] = -1.0 / 0.75
        row[idx["missing__" + name]] = -100.0
        row[idx["missing__PRIORLIVE"]] = -100.0
        offset = -zero / unit - 0.85 / 0.75
        hidden.extend((row.copy(), row.copy()))
        offsets.extend((offset, offset - 1.0))
        effects.extend((0.20, -0.20))

    W1 = np.asarray(hidden)
    W2 = np.zeros((2, len(hidden)))
    W2[positive] = effects
    return {"W0": W0, "b": b, "W1": W1,
            "b1": np.asarray(offsets), "W2": W2}
