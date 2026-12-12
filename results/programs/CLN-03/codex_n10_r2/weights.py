"""A hand-written, bounded organ-dysfunction score; no learned parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    death = classes.index("in_hospital_death")
    n = len(features)
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    rows, offsets, effects = [], [], []

    def linear(name, coefficient):
        w0[death, idx[name]] += coefficient

    def ramp(terms, start, end, effect):
        """effect * clip((sum(terms*x)-start)/(end-start), 0, 1)."""
        row = np.zeros(n, dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] = coefficient / (end - start)
        offset = -start / (end - start)
        rows.extend((row, row.copy()))
        offsets.extend((offset, offset - 1.0))
        effects.extend((effect, -effect))

    def latest(name):
        return {name + "_last": 1.0}

    # Age and admission context. Cardiac surgery often entails planned support.
    bias[death] = -3.8 - 0.035 * (55.0 - 18.0)
    ramp({"Age": 1.0}, 18.0, 90.0, 0.035 * (90.0 - 18.0))
    linear("ICUType_CSRU", -1.50)
    linear("ICUType_MICU", 0.35)
    linear("ICUType_SICU", 0.00)
    linear("MechVent_last", 0.20)
    linear("Lactate_missing", -0.12)
    linear("Bilirubin_missing", -0.10)
    linear("Albumin_missing", -0.05)

    # Best and latest GCS distinguish persistent dysfunction from a transient
    # sedated nadir. A two-point allowance softens intubation-related depression.
    ramp({"GCS_last": 1.0, "MechVent_last": 2.0}, 15.0, 3.0, 2.30)
    ramp({"GCS_max": 1.0, "MechVent_last": 2.0}, 15.0, 3.0, 1.10)

    # Azotemia combines renal dysfunction, catabolism, and reduced perfusion.
    ramp(latest("BUN"), 18.0, 60.0, 1.10)
    ramp(latest("BUN"), 60.0, 150.0, 0.50)
    ramp(latest("Creatinine"), 1.5, 5.5, 0.40)
    ramp({"Lactate_max": 1.0}, 2.0, 10.0, 0.35)
    ramp({"Lactate_last": 1.0}, 2.0, 8.0, 1.15)
    ramp({"Lactate_min": 1.0}, 2.0, 6.0, 0.50)
    ramp(latest("HCO3"), 22.0, 12.0, 0.75)
    ramp(latest("pH"), 7.35, 7.10, 0.80)

    # Hepatic, hematologic, and nutritional reserve.
    ramp(latest("Bilirubin"), 1.5, 10.0, 0.80)
    ramp(latest("AST"), 200.0, 2000.0, 0.45)
    ramp(latest("Platelets"), 100.0, 20.0, 0.75)
    ramp(latest("Albumin"), 3.5, 1.5, 0.60)
    ramp(latest("WBC"), 15.0, 40.0, 0.45)
    ramp(latest("WBC"), 3.5, 1.0, 0.35)

    # Electrolyte derangements have asymmetric high and low tails.
    ramp(latest("Na"), 145.0, 160.0, 0.65)
    ramp(latest("Na"), 130.0, 115.0, 0.45)
    ramp(latest("K"), 5.5, 7.0, 0.40)

    # Moderate contributions per pressure method avoid excessive duplication.
    ramp(latest("MAP"), 65.0, 40.0, 0.70)
    ramp(latest("NIMAP"), 65.0, 40.0, 0.70)
    ramp(latest("HR"), 100.0, 150.0, 0.70)
    ramp(latest("HR"), 55.0, 30.0, 0.40)
    ramp({"HR_min": 1.0}, 85.0, 130.0, 0.40)
    ramp(latest("RespRate"), 22.0, 40.0, 0.65)
    ramp({"RespRate_min": 1.0}, 20.0, 32.0, 0.35)
    ramp(latest("Temp"), 36.0, 33.0, 0.45)

    # Oxygen support and an affine proxy for a PaO2/FiO2 deficit. The latter
    # avoids dividing by an unreliable or absent FiO2 value.
    ramp({"FiO2_last": 1.0}, 0.4, 1.0, 0.40)
    ramp({"FiO2_last": 250.0, "PaO2_last": -1.0,
          "FiO2_missing": -250.0, "PaO2_missing": -250.0},
         0.0, 150.0, 0.60)
    ramp({"SaO2_last": 1.0}, 90.0, 70.0, 0.50)

    # Per-entry urine is not a daily total; use only a small low-maximum signal.
    ramp({"Urine_max": 1.0, "Urine_missing": 150.0}, 150.0, 25.0, 0.60)

    w1 = np.asarray(rows, dtype=np.float64)
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[death] = effects
    return {"W0": w0, "b": bias, "W1": w1,
            "b1": np.asarray(offsets, dtype=np.float64), "W2": w2}
