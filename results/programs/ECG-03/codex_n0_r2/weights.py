"""Hand-specified ECG morphology rules; no training or external inputs."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    if len(features) != 93 or len(idx) != 93:
        raise ValueError("Expected 93 distinct ECG measurements")
    if len(classes) != 2 or set(classes) != {"no_mi_statement", "mi_statement"}:
        raise ValueError("Unexpected class names")

    mi = classes.index("mi_statement")
    w0 = np.zeros((2, len(features)), dtype=np.float64)
    bias = np.zeros(2, dtype=np.float64)
    bias[mi] = -1.65
    hidden_weights, hidden_bias, output_weights = [], [], []

    def combine(*terms):
        """Add (multiplier, coefficient dictionary) terms."""
        result = {}
        for multiplier, coefficients in terms:
            for name, value in coefficients.items():
                result[name] = result.get(name, 0.0) + multiplier * value
        return result

    def average(kind, leads):
        return {kind + "_" + lead: 1.0 / len(leads) for lead in leads}

    def ramp(coefficients, low, high, strength):
        """Add strength * clip((coefficients @ x - low)/(high-low), 0, 1)."""
        row = np.zeros(len(features), dtype=np.float64)
        width = high - low
        if width <= 0:
            raise ValueError("A ramp needs a positive width")
        for name, value in coefficients.items():
            row[idx[name]] = value / width
        hidden_weights.extend((row, row.copy()))
        hidden_bias.extend((-low / width, -high / width))
        output_weights.extend((strength, -strength))

    def initial_q_shape(leads):
        # With a positive main R: an unusually negative preceding Q.
        # With a negative main R: too little preceding positive r for its size.
        # A positive following deflection adds modest support for a Qr pattern.
        # This is a morphology proxy, not a measured Q duration or literal Q/R.
        return combine(
            (-1.0, average("Q_Amp", leads)),
            (-0.22, average("R_Amp", leads)),
            (0.10, average("S_Amp", leads)),
        )

    # Loss of the early positive deflection in successive anterior leads.
    # R is positive for a positive dominant complex; Q usually holds the early
    # positive r when the dominant complex is negative. Neither name alone is
    # an anatomical R amplitude. Saturate each positive contribution so large
    # normal voltages do not keep reducing the infarction score.
    # Four ReLUs per lead, 16 total. Rare same-sign Q/R can give negative support.
    for lead, amplitude, strength in (
        ("V1", 0.08, 0.30),
        ("V2", 0.20, 0.85),
        ("V3", 0.25, 0.80),
        ("V4", 0.40, 0.65),
    ):
        bias[mi] += strength
        ramp({"Q_Amp_" + lead: 1.0}, 0.0, amplitude, -strength)
        ramp({"R_Amp_" + lead: 1.0}, 0.0, amplitude, -strength)

    # Initial-deflection abnormalities, pooled within anatomical territories.
    # Isolated lead III is weak evidence: pair it with aVF and use a higher floor.
    # Seven paired rules and two individual inferior rules: 18 more ReLUs.
    for leads, low, width, strength in (
        (("II", "aVF"), 0.035, 0.16, 1.25),
        (("III", "aVF"), 0.060, 0.20, 0.65),
        (("I", "aVL"), 0.040, 0.18, 0.70),
        (("V5", "V6"), 0.040, 0.20, 0.80),
        (("V2", "V3"), 0.035, 0.18, 0.80),
        (("V3", "V4"), 0.035, 0.20, 0.65),
        (("V4", "V5"), 0.040, 0.20, 0.55),
        (("II",), 0.025, 0.18, 0.40),
        (("aVF",), 0.035, 0.18, 0.30),
    ):
        ramp(initial_q_shape(leads), low, low + width, strength)

    inferior_st = average("ST_Elev", ("II", "III", "aVF"))
    high_lateral_st = average("ST_Elev", ("I", "aVL"))
    anterior_st = average("ST_Elev", ("V2", "V3", "V4"))
    lateral_st = average("ST_Elev", ("I", "aVL", "V5", "V6"))

    # Regional elevation with reciprocal support. ECGdeli ST estimates are
    # noisy and anterior medians are already positive, so these are modest,
    # broad ramps rather than textbook J-point cutoffs. Six rules: 12 ReLUs.
    ramp(combine((1.0, inferior_st), (-0.5, high_lateral_st)),
         0.10, 0.45, 0.55)
    ramp(combine((1.0, anterior_st), (-0.35, inferior_st)),
         0.32, 0.72, 0.40)
    ramp(combine((1.0, lateral_st), (-0.4, inferior_st)),
         0.12, 0.47, 0.40)
    for territory in (inferior_st, anterior_st, lateral_st):
        ramp(combine((-1.0, territory)), 0.14, 0.49, 0.25)

    # Inverted T waves are supportive but nonspecific. Do not treat isolated
    # inversion in III, aVR, or V1 as infarction. Three rules: six ReLUs.
    inferior_t = average("T_Amp", ("II", "aVF"))
    anterior_t = average("T_Amp", ("V2", "V3", "V4"))
    lateral_t = average("T_Amp", ("I", "V5", "V6"))
    for territory, low, high, strength in (
        (inferior_t, 0.015, 0.215, 0.35),
        (anterior_t, 0.010, 0.310, 0.45),
        (lateral_t, 0.010, 0.210, 0.35),
    ):
        ramp(combine((-1.0, territory)), low, high, strength)

    # Posterior mirror pattern: dominant positive anterior complexes with
    # anterior ST depression. Increasing QRS width makes this less persuasive
    # because right bundle branch block is a common alternative. Two ReLUs.
    posterior = combine(
        (1.0, average("R_Amp", ("V1", "V2"))),
        (-1.2, average("ST_Elev", ("V1", "V2"))),
        (-0.010, {"QRS_Dur_Global": 1.0}),
    )
    ramp(posterior, 0.60 - 1.60, 1.50 - 1.60, 0.40)

    # Small, bounded discounts for conduction delay and a high-voltage pattern.
    # ECGdeli global QRS duration has median 160 ms, so 120 ms is not an
    # appropriate bundle-branch-block threshold here. Four ReLUs.
    ramp({"QRS_Dur_Global": 1.0}, 190.0, 245.0, -0.45)
    ramp({"R_Amp_V2": -1.0, "R_Amp_V5": 1.0}, 3.8, 5.8, -0.40)

    # A QRS abnormality plus T inversion in the same territory adds support.
    # These are additive affine combinations, not hard conjunctions. Six ReLUs.
    for leads, t_wave, strength in (
        (("II", "aVF"), inferior_t, 0.45),
        (("V2", "V3", "V4"), anterior_t, 0.45),
        (("I", "V5", "V6"), lateral_t, 0.35),
    ):
        concordant = combine((1.0, initial_q_shape(leads)), (-0.35, t_wave))
        ramp(concordant, 0.06, 0.26, strength)

    if len(hidden_weights) != 64:
        raise AssertionError("The hand-written model must have 64 hidden units")
    w2 = np.zeros((2, 64), dtype=np.float64)
    w2[mi] = output_weights
    return {
        "W0": w0,
        "b": bias,
        "W1": np.asarray(hidden_weights, dtype=np.float64),
        "b1": np.asarray(hidden_bias, dtype=np.float64),
        "W2": w2,
    }
