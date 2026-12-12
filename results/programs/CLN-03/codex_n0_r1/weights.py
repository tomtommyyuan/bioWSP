import numpy as np


def build(features, classes):
    """Build a hand-specified, bounded clinical severity score; no fitting or I/O.

    Each clinical term is points * clip((value - start)/(stop - start), 0, 1).
    Two ReLUs implement each clip exactly. A stop below start scores low values.
    Coefficients and thresholds are clinical judgments, not estimated parameters.
    """
    if len(features) != 159 or len(set(features)) != 159:
        raise ValueError("Expected 159 distinct feature names")
    if len(classes) != 2 or set(classes) != {"survivor", "in_hospital_death"}:
        raise ValueError("Expected survivor and in_hospital_death classes")

    idx = {name: i for i, name in enumerate(features)}
    death = classes.index("in_hospital_death")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    bias[death] = -3.8

    # Admission context: routine cardiac surgery has a lower baseline risk.
    w0[death, idx["ICUType_CSRU"]] = -1.10
    w0[death, idx["ICUType_MICU"]] = 0.15
    w0[death, idx["ICUType_SICU"]] = 0.05

    # A recorded MechVent value is always 1. Use its presence indicator so
    # duplicated min/max/last values do not count ventilation three times.
    # Other measurement-presence effects are deliberately small.
    for indicator, points in (
        ("MechVent_missing", 0.35),
        ("Lactate_missing", 0.08),
        ("Bilirubin_missing", 0.06),
        ("Albumin_missing", 0.04),
        ("pH_missing", 0.04),
    ):
        bias[death] += points
        w0[death, idx[indicator]] -= points

    rows, offsets, outputs = [], [], []

    def blend(variable, **parts):
        return {variable + "_" + part: weight for part, weight in parts.items()}

    def ramp(coefficients, start, stop, points):
        """Add one bounded contribution of a linear combination of inputs."""
        width = float(stop - start)
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[idx[name]] = coefficient / width
        offset = -float(start) / width
        rows.extend((row, row.copy()))
        offsets.extend((offset, offset - 1.0))
        outputs.extend((float(points), -float(points)))

    # Age and neurologic dysfunction. Best GCS reflects failure to awaken;
    # current GCS matters more than a potentially sedated early minimum.
    ramp({"Age": 1.0}, 40.0, 90.0, 1.60)
    ramp({"GCS_max": 1.0}, 15.0, 3.0, 1.05)
    ramp(blend("GCS", last=0.80, min=0.20), 15.0, 3.0, 1.15)

    # Renal dysfunction: BUN carries more weight than creatinine. The second
    # BUN ramp makes the response steeper at moderate elevations and flatter
    # at high values. These are two parts of one concave uremia score.
    bun = blend("BUN", last=0.65, max=0.35)
    ramp(bun, 20.0, 100.0, 1.00)
    ramp(bun, 20.0, 45.0, 0.20)
    ramp(blend("Creatinine", last=0.65, max=0.35), 1.3, 4.0, 0.35)

    # Urine is a volume per entry, not an hourly rate or a 24-hour total.
    # Only a low maximum gets a weak contribution. Missing urine is neutral.
    ramp({"Urine_max": 1.0, "Urine_missing": 100.0}, 100.0, 0.0, 0.35)

    # Hepatic dysfunction, reserve, and hematologic abnormalities.
    ramp(blend("Albumin", last=0.60, min=0.40), 3.5, 1.5, 0.60)
    ramp(blend("Bilirubin", last=0.70, max=0.30), 1.2, 10.0, 0.70)
    ramp(blend("Platelets", last=0.70, min=0.30), 150.0, 30.0, 0.65)
    ramp(blend("WBC", last=0.70, max=0.30), 15.0, 40.0, 0.35)
    ramp(blend("WBC", last=0.70, min=0.30), 4.0, 1.0, 0.45)

    # Lactate persistence adds information beyond an isolated peak. Giving
    # each component a separate cap also limits the influence of one outlier.
    ramp({"Lactate_max": 1.0}, 2.0, 10.0, 0.45)
    ramp({"Lactate_last": 1.0}, 2.0, 8.0, 0.80)
    ramp({"Lactate_min": 1.0}, 2.0, 6.0, 0.35)
    ramp(blend("pH", last=0.75, min=0.25), 7.35, 7.0, 0.95)
    ramp(blend("HCO3", last=0.65, min=0.35), 22.0, 10.0, 0.65)
    ramp(blend("pH", last=0.75, max=0.25), 7.50, 7.70, 0.25)
    ramp(blend("Na", last=0.75, max=0.25), 145.0, 160.0, 0.55)
    ramp(blend("Na", last=0.75, min=0.25), 130.0, 115.0, 0.35)
    ramp(blend("K", last=0.60, max=0.40), 5.5, 7.5, 0.25)
    ramp(blend("Glucose", last=0.30, min=0.70), 60.0, 25.0, 0.25)

    # Circulation: blend the last pressure with a less influential minimum.
    # The two measurement methods have modest individual weights because
    # they may describe the same hypotensive episode. Normal imputation is
    # outside each low-pressure ramp, so an absent method adds no severity.
    ramp(blend("MAP", last=0.75, min=0.25), 70.0, 40.0, 0.60)
    ramp(blend("NIMAP", last=0.75, min=0.25), 70.0, 40.0, 0.55)
    ramp(blend("HR", last=0.65, max=0.35), 100.0, 150.0, 0.55)
    ramp(blend("HR", last=0.70, min=0.30), 55.0, 30.0, 0.35)
    ramp(blend("Temp", last=0.75, min=0.25), 36.0, 33.0, 0.60)
    ramp(blend("Temp", last=0.50, max=0.50), 38.5, 41.0, 0.20)

    # Respiratory support and dysfunction. FiO2 is a fraction, SaO2 a percent.
    ramp(blend("RespRate", last=0.60, max=0.40), 22.0, 40.0, 0.40)
    ramp(blend("FiO2", last=0.80, min=0.20), 0.40, 1.0, 0.55)

    # A low-weight oxygenation proxy: 300*FiO2 - PaO2 is positive below a
    # P/F ratio of 300. It is NOT an actual ratio or a paired blood-gas value;
    # last observations may be asynchronous. Either missing variable turns
    # this term off throughout the physiological FiO2 range [0.21, 1].
    ramp(
        {
            "FiO2_last": 300.0,
            "PaO2_last": -1.0,
            "FiO2_missing": -400.0,
            "PaO2_missing": -400.0,
        },
        0.0,
        150.0,
        0.55,
    )
    ramp(blend("SaO2", last=0.80, min=0.20), 94.0, 80.0, 0.40)

    if len(rows) != 64:
        raise AssertionError("The model must use exactly 64 hidden units")
    w2 = np.zeros((2, len(rows)), dtype=np.float64)
    w2[death] = np.asarray(outputs, dtype=np.float64)
    return {
        "W0": w0,
        "b": bias,
        "W1": np.asarray(rows, dtype=np.float64),
        "b1": np.asarray(offsets, dtype=np.float64),
        "W2": w2,
    }
