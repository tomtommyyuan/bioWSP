import numpy as np


def build(features, classes):
    """Build a fixed clinical heuristic; no fitting, data access, or randomness.

    Each ramp contributes amplitude * clip((value - start) / (end - start),
    0, 1), implemented as two ReLUs. Descending endpoints describe a risk
    that rises as a value falls. All constants are hand specified.
    """
    if len(features) != 80 or len(set(features)) != 80:
        raise ValueError("Expected 80 distinct feature names")
    if len(classes) != 2 or set(classes) != {"no_sepsis", "sepsis"}:
        raise ValueError("Expected the no_sepsis and sepsis classes")

    index = {name: i for i, name in enumerate(features)}
    positive = classes.index("sepsis")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -4.5
    hidden_rows, hidden_biases, output_weights = [], [], []

    def hinge(coefficients, offset, amplitude):
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in coefficients.items():
            row[index[name]] = coefficient
        hidden_rows.append(row)
        hidden_biases.append(float(offset))
        output_weights.append(float(amplitude))

    def bounded_projection(coefficients, offset, amplitude):
        hinge(coefficients, offset, amplitude)
        hinge(coefficients, offset - 1.0, -amplitude)

    def ramp(name, start, end, amplitude):
        scale = 1.0 / (end - start)
        bounded_projection({name: scale}, -start * scale, amplitude)

    # (feature, risk starts here, risk reaches its cap here, maximum score)
    # Inflammatory and respiratory signs get more weight than nonspecific
    # organ abnormalities. Correlated markers share relatively small weights.
    ramps = (
        ("HR",                85.0, 125.0, 0.90),
        ("Temp",              37.2,  39.2, 1.60),
        ("Temp",              36.0,  34.5, 0.70),
        ("Resp",              18.0,  30.0, 1.10),
        ("MAP",               75.0,  50.0, 0.60),
        ("SBP",              110.0,  80.0, 0.30),
        ("O2Sat",             95.0,  85.0, 0.25),
        ("FiO2",               0.30,  0.80, 0.40),
        ("Lactate",            1.5,   5.0, 1.00),
        ("WBC",               10.0,  24.0, 0.80),
        ("WBC",                4.0,   1.0, 0.55),
        ("Platelets",        150.0,  50.0, 0.55),
        ("BUN",               20.0,  65.0, 0.40),
        ("Creatinine",         1.2,   3.5, 0.30),
        ("Bilirubin_total",    1.2,   5.0, 0.35),
        ("Bilirubin_direct",   0.5,   3.0, 0.12),
        ("BaseExcess",        -2.0, -10.0, 0.25),
        ("HCO3",              22.0,  14.0, 0.20),
        ("pH",                 7.33,  7.15, 0.20),
        ("PaCO2",             35.0,  25.0, 0.12),
        ("Glucose",          140.0, 260.0, 0.20),
        ("Glucose",           75.0,  45.0, 0.12),
        ("PTT",               38.0,  70.0, 0.12),
        ("AST",               50.0, 250.0, 0.12),
        ("Hct",               32.0,  22.0, 0.10),
        ("Calcium",            8.3,   7.0, 0.12),
        ("Age",               45.0,  85.0, 0.25),
        ("HospAdmTime",      -24.0, -240.0, 0.40),
    )
    for specification in ramps:
        ramp(*specification)

    # A saturating duration prior: 0, .75, 1.20, 1.45 at ICU hours
    # 1, 24, 72, 168. Adjacent segments share hinges, using only four units.
    # These are clinical prior choices, not estimated cohort frequencies.
    time_knots = (1.0, 24.0, 72.0, 168.0)
    time_slopes = (0.75 / 23.0, 0.45 / 48.0, 0.25 / 96.0, 0.0)
    previous_slope = 0.0
    for knot, slope in zip(time_knots, time_slopes):
        hinge({"ICULOS": 1.0 / 24.0}, -knot / 24.0,
              24.0 * (slope - previous_slope))
        previous_slope = slope

    # Small bounded bonuses for combined patterns. These are projections,
    # not logical ANDs: a sufficiently abnormal single component can activate
    # one. Their caps limit double counting of the individual markers.
    bounded_projection(
        {"HR": 1.0 / 45.0, "Resp": 1.0 / 14.0, "Temp": 1.0 / 1.8},
        -90.0 / 45.0 - 18.0 / 14.0 - 37.2 / 1.8 - 1.0,
        0.40,
    )
    bounded_projection(
        {"WBC": 1.0 / 14.0, "Lactate": 1.0 / 3.5, "MAP": -1.0 / 30.0},
        -10.0 / 14.0 - 1.5 / 3.5 + 75.0 / 30.0 - 1.0,
        0.35,
    )

    # A current measurement is weak evidence of contemporaneous assessment.
    # Missing=1 means carried forward, not that the value is normal: retained
    # abnormalities keep their full clinical contributions in either case.
    measurement_bonuses = {
        "HR": 0.02, "MAP": 0.02, "Resp": 0.03, "Temp": 0.05,
        "WBC": 0.10, "Lactate": 0.20, "Platelets": 0.03,
        "BUN": 0.02, "Creatinine": 0.02, "Bilirubin_total": 0.05,
        "Bilirubin_direct": 0.02, "PTT": 0.03, "BaseExcess": 0.04,
        "FiO2": 0.03,
    }
    for name, bonus in measurement_bonuses.items():
        W0[positive, index[name + "_missing"]] = -bonus
        b[positive] += bonus

    if len(hidden_rows) != 64:
        raise AssertionError("The fixed architecture must have 64 hidden units")
    W2 = np.zeros((2, len(hidden_rows)), dtype=np.float64)
    W2[positive] = output_weights
    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(hidden_rows),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": W2,
    }
