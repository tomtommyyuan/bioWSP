import numpy as np

DESIGN = "08_prolonged_exposure"


def build(features, classes):
    """Hand-specified, bounded clinical risk contributions; no fitting or I/O."""
    index = {name: i for i, name in enumerate(features)}
    n = len(features)
    w0 = np.zeros((len(classes), n), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)
    sepsis = classes.index("sepsis")
    bias[sepsis] = -4.5
    rows, offsets, output = [], [], []

    def ramp(name, normal, severe, contribution):
        # contribution * clip((value - normal)/(severe - normal), 0, 1)
        row = np.zeros(n, dtype=np.float64)
        row[index[name]] = 1.0 / (severe - normal)
        offset = -normal / (severe - normal)
        rows.extend((row, row.copy()))
        offsets.extend((offset, offset - 1.0))
        output.extend((contribution, -contribution))

    # Inflammation and vital signs: broad early changes, capped at severe levels.
    ramp("HR", 75, 125, 1.50)
    ramp("Resp", 16, 30, 2.00)
    ramp("Temp", 37, 39.5, 3.00)
    ramp("Temp", 36, 34, 0.40)
    ramp("MAP", 80, 50, 0.50)
    ramp("SBP", 110, 80, 0.25)
    ramp("O2Sat", 96, 86, 0.25)
    ramp("FiO2", 0.30, 0.80, 0.30)
    ramp("WBC", 10, 22, 0.50)
    ramp("WBC", 4, 1, 0.50)

    # Perfusion and organ dysfunction. Correlated measurements get modest weights.
    ramp("Lactate", 1.5, 5, 0.60)
    ramp("BUN", 20, 70, 0.60)
    ramp("Creatinine", 1.2, 3.5, 0.20)
    ramp("Bilirubin_total", 1.2, 6, 0.35)
    ramp("Platelets", 150, 50, 0.35)
    ramp("BaseExcess", -3, -12, 0.20)
    ramp("pH", 7.33, 7.10, 0.15)
    ramp("HCO3", 22, 12, 0.10)
    ramp("Glucose", 140, 300, 0.10)
    ramp("AST", 40, 240, 0.10)
    ramp("PTT", 35, 75, 0.15)
    ramp("Hct", 32, 20, 0.10)

    # Susceptibility and accumulated hospital exposure, with bounded effects.
    ramp("Age", 50, 85, 0.40)
    ramp("HospAdmTime", 0, -168, 1.00)
    ramp("HospAdmTime", -168, -336, 0.30)
    ramp("ICULOS", 6, 24, 0.50)
    ramp("ICULOS", 24, 72, 1.50)
    ramp("ICULOS", 72, 168, 2.50)
    ramp("ICULOS", 168, 336, 1.50)
    ramp("ICULOS", 336, 720, 1.00)
    w0[sepsis, index["Unit1"]] = 0.75
    w0[sepsis, index["Unit2"]] = -0.50

    # A measurement in this hour weakly indicates active clinical reassessment.
    # Missing=1 means no *current* measurement, not no prior measurement.
    observed_bonus = {
        "Lactate": 0.35,
        "Temp": 0.12,
        "WBC": 0.12,
        "Creatinine": 0.08,
        "Bilirubin_total": 0.10,
        "pH": 0.08,
        "FiO2": 0.08,
    }
    for name, contribution in observed_bonus.items():
        w0[sepsis, index[name + "_missing"]] -= contribution
        bias[sepsis] += contribution

    w1 = np.stack(rows)
    w2 = np.zeros((len(classes), len(rows)), dtype=np.float64)
    w2[sepsis] = output
    return {"W0": w0, "b": bias, "W1": w1,
            "b1": np.asarray(offsets, dtype=np.float64), "W2": w2}
