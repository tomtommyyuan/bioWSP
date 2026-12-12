import numpy as np


def build(features, classes):
    """Build a deterministic, hand-written ICU severity score; no fitting or I/O.

    Each numeric contribution is a capped ramp implemented with two ReLUs:
        amplitude * (relu(z) - relu(z - 1)).
    Thus even a very abnormal value has a bounded contribution. The thresholds
    are clinical heuristics, not coefficients copied from a fitted risk model.
    The death-minus-survival logit is the score; it is not calibrated mortality.
    """
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 159 or len(idx) != 159:
        raise ValueError("Expected 159 distinct feature names")
    if len(classes) != 2 or set(classes) != {"survivor", "in_hospital_death"}:
        raise ValueError("Expected the two mortality classes")
    death = classes.index("in_hospital_death")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    bias[death] = -4.30
    rows, offsets, outputs = [], [], []

    def linear(name, coefficient):
        w0[death, idx[name]] += coefficient

    def ramp(terms, offset, width, amplitude):
        """Add amplitude * clip((terms @ x + offset) / width, 0, 1)."""
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] += coefficient / width
        rows.extend((row, row.copy()))
        offsets.extend((offset / width, offset / width - 1.0))
        outputs.extend((amplitude, -amplitude))

    def high(terms, normal_limit, cap, amplitude):
        ramp(terms, -normal_limit, cap - normal_limit, amplitude)

    def low(terms, normal_limit, cap, amplitude):
        ramp({name: -value for name, value in terms.items()},
             normal_limit, normal_limit - cap, amplitude)

    def mix(variable, statistic, fraction):
        """Blend an extreme with the last value, favoring persistent illness."""
        return {variable + "_" + statistic: fraction,
                variable + "_last": 1.0 - fraction}

    # Broad admission context. Ventilation denotes any documented use, not
    # ongoing ventilation at 48 hours; postoperative use is often routine.
    linear("ICUType_CSRU", -1.10)
    linear("ICUType_MICU", 0.25)
    linear("ICUType_CCU", -0.10)
    linear("MechVent_max", 0.35)

    # Very small clinical-testing priors. A missing, normally imputed laboratory
    # value has no physiological penalty. Test ordering is only weak evidence.
    for variable, evidence in (("Lactate", 0.12), ("Bilirubin", 0.10),
                               ("Albumin", 0.08), ("pH", 0.06)):
        bias[death] += evidence
        linear(variable + "_missing", -evidence)

    # 1: age; no extrapolation beyond the oldest-adult range.
    high({"Age": 1.0}, 35.0, 85.0, 1.60)

    # 2-4: consciousness. Last and best observed GCS outweigh the nadir.
    # Discount the nadir when ventilation or cardiac surgery suggests sedation.
    low({"GCS_last": 1.0}, 15.0, 3.0, 1.60)
    low({"GCS_max": 1.0}, 15.0, 3.0, 0.70)
    ramp({"GCS_min": -1.0, "MechVent_max": -3.0,
          "ICUType_CSRU": -3.0}, 15.0, 12.0, 0.30)

    # 5-6: renal dysfunction. BUN also reflects systemic catabolic illness;
    # creatinine receives less weight to limit counting renal dysfunction twice.
    high(mix("BUN", "max", 0.30), 22.0, 100.0, 1.20)
    high(mix("Creatinine", "max", 0.20), 1.30, 5.00, 0.50)

    # 7-8: tissue hypoperfusion, with more weight on unresolved lactatemia.
    high({"Lactate_max": 1.0}, 2.0, 12.0, 0.65)
    high({"Lactate_last": 1.0}, 2.0, 8.0, 1.00)

    # 9-12: hypotension. Each measurement route has a modest, separately capped
    # contribution. Missing pressures are imputed normal and contribute zero.
    low({"MAP_min": 1.0}, 65.0, 30.0, 0.40)
    low({"NIMAP_min": 1.0}, 65.0, 30.0, 0.35)
    low({"MAP_last": 1.0}, 70.0, 40.0, 0.55)
    low({"NIMAP_last": 1.0}, 70.0, 40.0, 0.50)

    # 13-15: cardiovascular and respiratory stress. A brief bradycardic nadir
    # is deliberately weak evidence because minima can include artifacts.
    high(mix("HR", "max", 0.50), 100.0, 155.0, 0.70)
    low(mix("HR", "min", 0.70), 50.0, 25.0, 0.30)
    high(mix("RespRate", "max", 0.35), 24.0, 40.0, 0.65)

    # 16-17: continuing oxygen support and hypoxemia. These summaries need not
    # be simultaneous, so they are not treated as a measured PaO2/FiO2 ratio.
    high({"FiO2_last": 1.0}, 0.40, 0.90, 0.65)
    low(mix("PaO2", "min", 0.25), 70.0, 40.0, 0.50)

    # 18-19: metabolic disturbance and acidemia, with moderate weights because
    # they overlap with lactate, shock, and renal dysfunction.
    low(mix("HCO3", "min", 0.40), 22.0, 10.0, 0.75)
    low(mix("pH", "min", 0.35), 7.32, 7.02, 0.75)

    # 20-22: hematologic/hepatic organ dysfunction and low protein reserve.
    low(mix("Platelets", "min", 0.35), 150.0, 30.0, 0.80)
    high(mix("Bilirubin", "max", 0.25), 1.20, 12.0, 0.85)
    low(mix("Albumin", "min", 0.50), 3.30, 1.50, 0.65)

    # 23-26: clinically substantial electrolyte abnormalities in either direction.
    high(mix("Na", "max", 0.25), 146.0, 162.0, 0.60)
    low(mix("Na", "min", 0.25), 132.0, 115.0, 0.40)
    high(mix("K", "max", 0.35), 5.30, 7.00, 0.35)
    low(mix("K", "min", 0.35), 3.00, 2.00, 0.18)

    # 27-30: inflammatory response, leukopenia, and temperature disturbance.
    high(mix("WBC", "max", 0.30), 15.0, 40.0, 0.35)
    low(mix("WBC", "min", 0.30), 3.50, 0.50, 0.55)
    low(mix("Temp", "min", 0.25), 35.5, 32.0, 0.65)
    high(mix("Temp", "max", 0.25), 38.5, 41.0, 0.30)

    # 31-32: severe anemia and hypoglycemia; both can be transient/correctable.
    low(mix("HCT", "min", 0.25), 28.0, 18.0, 0.25)
    low(mix("Glucose", "min", 0.70), 65.0, 30.0, 0.35)

    if len(rows) != 64:
        raise AssertionError("The hand-written model must use 64 hidden units")
    w2 = np.zeros((2, len(rows)), dtype=np.float64)
    w2[death] = outputs
    return {"W0": w0, "b": bias, "W1": np.asarray(rows),
            "b1": np.asarray(offsets), "W2": w2}
