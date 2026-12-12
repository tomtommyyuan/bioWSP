"""A hand-specified, bounded ICU mortality ranking score; no fitted values."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    death = classes.index("in_hospital_death")
    n = len(features)
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    bias[death] = -4.15
    rows, offsets, outputs = [], [], []

    def ramp(terms, start, end, effect):
        """Add effect * clip((sum(terms*x)-start)/(end-start), 0, 1).

        A decreasing ramp is specified by end < start. Two ReLUs give
        an exact cap, so an extreme measurement has only bounded influence.
        """
        row = np.zeros(n, dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient / (end - start)
        offset = -start / (end - start)
        rows.extend((row, row.copy()))
        offsets.extend((offset, offset - 1.0))
        outputs.extend((effect, -effect))

    def recent(name, extreme, fraction):
        return {name + "_" + extreme: fraction, name + "_last": 1.0 - fraction}

    def observed(name, effect):
        # A missing ventilation flag means undocumented ventilation, not a
        # measured value of zero. Use a small effect for its documentation.
        bias[death] += effect
        w0[death, idx[name + "_missing"]] -= effect

    # Admission context. Demographics with weak or ambiguous directions
    # (sex, height, and weight) deliberately receive zero coefficients.
    w0[death, idx["ICUType_CSRU"]] = -1.10
    w0[death, idx["ICUType_MICU"]] = 0.15
    w0[death, idx["ICUType_SICU"]] = 0.05
    observed("MechVent", 0.25)
    observed("Lactate", 0.10)
    ramp({"Age": 1.0}, 35.0, 85.0, 1.40)

    # Consciousness: recent impairment carries most of the risk. Failure
    # ever to attain a reasonable GCS adds evidence of persistent impairment.
    # A small CSRU shift allows for routine postoperative sedation.
    gcs = recent("GCS", "min", 0.15)
    gcs["ICUType_CSRU"] = 1.5
    ramp(gcs, 14.0, 3.0, 1.60)
    ramp({"GCS_max": 1.0}, 13.0, 4.0, 0.65)

    # Renal function, hepatic function, and physiological reserve. BUN has
    # more weight than creatinine; their correlated effects remain modest.
    ramp(recent("BUN", "max", 0.40), 20.0, 100.0, 1.35)
    ramp(recent("Creatinine", "max", 0.40), 1.3, 5.5, 0.45)
    ramp(recent("Bilirubin", "max", 0.40), 1.2, 8.0, 0.75)
    ramp(recent("Albumin", "min", 0.40), 3.5, 1.5, 0.75)

    # Hypoperfusion and metabolic derangement. These effects are intentionally
    # shared between correlated markers rather than giving each full weight.
    ramp(recent("Lactate", "max", 0.35), 1.5, 8.0, 1.45)
    ramp(recent("pH", "min", 0.30), 7.35, 7.05, 1.00)
    ramp(recent("HCO3", "min", 0.35), 22.0, 10.0, 0.55)

    # Both pressure methods can appear in one stay. Each receives a partial
    # contribution, with emphasis on the last reading to reduce the influence
    # of an isolated low minimum or an arterial-line artifact.
    ramp(recent("MAP", "min", 0.25), 72.0, 42.0, 0.65)
    ramp(recent("NIMAP", "min", 0.25), 72.0, 42.0, 0.65)
    ramp(recent("HR", "max", 0.40), 105.0, 155.0, 0.65)
    ramp(recent("HR", "min", 0.25), 55.0, 30.0, 0.45)

    # Respiratory support and respiratory failure. Ignore maximum FiO2,
    # which often reflects brief preoxygenation. The oxygenation deficit
    # below uses the affine boundary PaO2 < 250 * FiO2; it is not a ratio of
    # independently sampled extrema. Require both variables to be recorded.
    ramp(recent("RespRate", "max", 0.35), 22.0, 40.0, 0.60)
    ramp(recent("FiO2", "min", 0.20), 0.35, 0.90, 0.45)
    ramp(
        {"FiO2_last": 250.0, "PaO2_last": -1.0,
         "FiO2_missing": -1000.0, "PaO2_missing": -1000.0},
        0.0, 125.0, 0.75,
    )
    ramp(recent("PaO2", "min", 0.20), 70.0, 40.0, 0.35)

    # Hematologic and electrolyte abnormalities. Separate tails allow a
    # U-shaped risk relationship without imposing risk on normal values.
    ramp(recent("Platelets", "min", 0.40), 150.0, 30.0, 0.80)
    ramp(recent("Na", "max", 0.40), 145.0, 160.0, 0.60)
    ramp(recent("Na", "min", 0.40), 130.0, 115.0, 0.45)
    ramp(recent("K", "max", 0.40), 5.3, 7.0, 0.50)
    ramp(recent("K", "min", 0.25), 3.0, 2.0, 0.25)

    # Last temperature is preferable to a sometimes spurious zero minimum.
    ramp({"Temp_last": 1.0}, 35.5, 33.0, 0.65)
    ramp(recent("Temp", "max", 0.25), 38.5, 41.0, 0.35)
    ramp(recent("WBC", "max", 0.40), 15.0, 40.0, 0.35)
    ramp(recent("WBC", "min", 0.40), 3.0, 0.5, 0.60)
    ramp(recent("HCT", "min", 0.30), 28.0, 16.0, 0.35)
    ramp(recent("Glucose", "min", 0.25), 65.0, 30.0, 0.35)
    ramp(recent("Glucose", "max", 0.35), 200.0, 450.0, 0.25)

    # Severe hepatocellular injury is supportive evidence, not a primary
    # driver. Urine is per chart entry: only uniformly tiny recorded volumes
    # contribute, and their weight is small because timing is unavailable.
    ramp(recent("AST", "max", 0.50), 250.0, 2000.0, 0.30)
    ramp({"Urine_max": 1.0}, 50.0, 0.0, 0.35)

    w1 = np.asarray(rows, dtype=np.float64)
    b1 = np.asarray(offsets, dtype=np.float64)
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[death] = outputs
    assert w1.shape == (64, n)
    return {"W0": w0, "b": bias, "W1": w1, "b1": b1, "W2": w2}
