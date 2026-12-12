"""A deterministic, hand-specified sepsis risk score; no learned parameters."""

import numpy as np

ICU_TIME_SCALE = 1.5
INFLAMMATION_SCALE = 1.5
ORGAN_SCALE = 0.6


def build(features, classes):
    index = {name: i for i, name in enumerate(features)}
    positive = classes.index("sepsis")
    n = len(features)
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    bias[positive] = -4.0
    hidden, offsets, output = [], [], []

    def linear(name, weight):
        w0[positive, index[name]] += weight

    def ramp(coefficients, start, stop, weight):
        """Add weight * clip((sum(a*x)-start)/(stop-start), 0, 1)."""
        row = np.zeros(n, dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[index[name]] = coefficient
        hidden.extend((row, row.copy()))
        offsets.extend((-start, -stop))
        output.extend((weight / (stop - start), -weight / (stop - start)))

    def high(name, start, stop, weight):
        ramp({name: 1.0}, start, stop, weight * feature_scale(name))

    def low(name, start, stop, weight):
        ramp({name: -1.0}, -start, -stop, weight * feature_scale(name))

    def feature_scale(name):
        if name in ("HR", "Resp", "Temp"):
            return INFLAMMATION_SCALE
        if name in ("Age", "ICULOS", "HospAdmTime", "WBC"):
            return 1.0
        return ORGAN_SCALE

    # Systemic inflammation: distinguish both temperature extremes and WBC tails.
    high("HR", 85.0, 125.0, 1.0)
    high("Resp", 18.0, 32.0, 1.2)
    high("Temp", 37.2, 39.2, 1.6)
    low("Temp", 36.0, 34.0, 0.7)
    high("WBC", 10.0, 22.0, 0.65)
    low("WBC", 4.0, 1.0, 0.55)

    # Hemodynamic stress, impaired perfusion, and oxygen requirement.
    low("MAP", 75.0, 50.0, 0.8)
    low("SBP", 110.0, 75.0, 0.5)
    low("O2Sat", 95.0, 85.0, 0.4)
    high("FiO2", 0.30, 0.80, 0.6)
    high("Lactate", 1.5, 5.0, 0.9)

    # Organ dysfunction; correlated measurements receive smaller contributions.
    low("Platelets", 150.0, 50.0, 0.7)
    high("BUN", 18.0, 70.0, 0.65)
    high("Creatinine", 1.2, 4.0, 0.35)
    high("Bilirubin_total", 1.2, 6.0, 0.5)
    low("BaseExcess", -2.0, -10.0, 0.35)
    low("HCO3", 22.0, 12.0, 0.25)
    low("pH", 7.33, 7.15, 0.3)
    high("Glucose", 140.0, 280.0, 0.2)
    high("PTT", 40.0, 90.0, 0.2)

    # Modest prior risk from age, prolonged admission, and medical ICU care.
    high("Age", 45.0, 85.0, 0.25)
    high("ICULOS", 6.0, 30.0, 0.45 * ICU_TIME_SCALE)
    high("ICULOS", 30.0, 96.0, 0.60 * ICU_TIME_SCALE)
    high("ICULOS", 96.0, 240.0, 0.40 * ICU_TIME_SCALE)
    low("HospAdmTime", -12.0, -168.0, 0.30)
    linear("Unit1", 0.15)
    linear("Unit2", -0.05)

    # Current-hour testing reflects clinical concern; carried values still count.
    for name, weight in (
        ("Lactate", 0.15), ("WBC", 0.10), ("Platelets", 0.05),
        ("BUN", 0.04), ("Creatinine", 0.04), ("HCO3", 0.04),
        ("Bilirubin_total", 0.05), ("pH", 0.04), ("FiO2", 0.04),
    ):
        linear(name + "_missing", -weight)
        bias[positive] += weight

    # A capped bonus for concurrence of fever, tachypnea, and tachycardia.
    ramp(
        {"Temp": 1.0, "Resp": 1.0 / 8.0, "HR": 1.0 / 40.0},
        37.5 + 20.0 / 8.0 + 90.0 / 40.0,
        39.0 + 28.0 / 8.0 + 120.0 / 40.0,
        0.4 * INFLAMMATION_SCALE,
    )

    # Departures from specified imputation values provide imperfect evidence
    # of previous testing, even when the current-hour measurement is absent.
    for name, normal, width, weight in (
        ("Lactate", 1.0, 0.25, 0.9),
        ("Bilirubin_direct", 0.2, 0.1, 0.6),
        ("Bilirubin_total", 0.7, 0.2, 0.6),
    ):
        ramp({name: 1.0}, normal, normal + width, weight)
        ramp({name: -1.0}, -normal, -normal + width, weight)

    w2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    w2[positive] = output
    return {
        "W0": w0, "b": bias,
        "W1": np.asarray(hidden), "b1": np.asarray(offsets), "W2": w2,
    }
