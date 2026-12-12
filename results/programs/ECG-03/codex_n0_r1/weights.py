"""Hand-specified ECG interpretation score; no data access or fitting.

Each rule contributes gain * clip((a @ x - threshold) / width, 0, 1).
Two ReLU units implement each rule exactly. All thresholds, coefficients,
widths, and gains below are fixed expert choices in the released units.
"""

import numpy as np


def build(features, classes):
    if len(features) != 93 or len(set(features)) != 93:
        raise ValueError("Expected 93 distinct ECG measurements")
    if len(classes) != 2 or set(classes) != {"no_mi_statement", "mi_statement"}:
        raise ValueError("Unexpected class names")

    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("mi_statement")
    rows, biases, gains = [], [], []

    def ramp(terms, threshold, width, gain):
        """Compile one bounded, piecewise-linear evidence term."""
        row = np.zeros(len(features), dtype=np.float64)
        for name, coefficient in terms.items():
            row[idx[name]] += coefficient / width
        rows.extend((row, row.copy()))
        biases.extend((-threshold / width, -threshold / width - 1.0))
        gains.extend((gain, -gain))

    def combine(*parts):
        result = {}
        for scale, terms in parts:
            for name, coefficient in terms.items():
                result[name] = result.get(name, 0.0) + scale * coefficient
        return result

    def lead_mean(kind, lead_weights):
        return {f"{kind}_{lead}": weight for lead, weight in lead_weights}

    # ECGdeli's R is the SIGNED main QRS deflection. For positive R,
    # -Q - rho*R detects an initial negative deflection large relative to R.
    # For negative R, the SAME expression is rho*abs(R) - Q: it detects
    # loss of the initial positive deflection before a dominant negative
    # complex. Negative R alone is not a pathological Q wave.
    ratios = {
        "I": 0.20, "II": 0.20, "III": 0.25, "aVL": 0.20,
        "aVF": 0.22, "V1": 0.10, "V2": 0.12, "V3": 0.15,
        "V4": 0.18, "V5": 0.20, "V6": 0.20,
    }

    def q_evidence(lead_weights):
        return combine(*(
            (weight, {f"Q_Amp_{lead}": -1.0,
                      f"R_Amp_{lead}": -ratios[lead]})
            for lead, weight in lead_weights
        ))

    # Ten local Q/QS rules. Small margins reject tiny deflections; bounding
    # keeps one large amplitude from overwhelming evidence in other leads.
    # V1 is used only with V2 below; isolated III receives little weight.
    #                  lead   margin  width  maximum contribution
    local_q = (
        ("I",   0.030, 0.18, 0.45),
        ("II",  0.025, 0.18, 0.80),
        ("III", 0.040, 0.20, 0.25),
        ("aVL", 0.030, 0.16, 0.40),
        ("aVF", 0.025, 0.18, 0.80),
        ("V2",  0.015, 0.14, 0.90),
        ("V3",  0.020, 0.16, 0.90),
        ("V4",  0.025, 0.20, 0.70),
        ("V5",  0.035, 0.22, 0.50),
        ("V6",  0.030, 0.20, 0.45),
    )
    for lead, margin, width, gain in local_q:
        ramp(q_evidence(((lead, 1.0),)), margin, width, gain)

    inferior = (("II", 0.40), ("aVF", 0.45), ("III", 0.15))
    high_lateral = (("I", 0.60), ("aVL", 0.40))
    lateral = (("V5", 0.50), ("V6", 0.50))
    anterior_t = (("V2", 0.50), ("V3", 0.50))
    anterolateral_t = (("V3", 0.50), ("V4", 0.50))

    # Six regional QRS rules reward abnormalities extending across related
    # leads. These are soft regional averages, not hard two-lead criteria.
    regional_q = (
        ((("V1", 0.35), ("V2", 0.65)), 0.015, 0.11, 0.80),
        ((("V2", 0.45), ("V3", 0.55)), 0.020, 0.13, 0.70),
        ((("V3", 0.40), ("V4", 0.60)), 0.025, 0.16, 0.55),
        (inferior,     0.025, 0.14, 1.15),
        (high_lateral, 0.030, 0.14, 0.50),
        (lateral,      0.035, 0.18, 0.60),
    )
    for leads, margin, width, gain in regional_q:
        ramp(q_evidence(leads), margin, width, gain)

    # Three weak late-transition rules. Dominant negativity is common in
    # V1--V3; extending to V5/V6 is more suggestive of extensive disease.
    for lead, margin, width, gain in (
        ("V4", 0.15, 0.90, 0.20),
        ("V5", 0.10, 0.75, 0.40),
        ("V6", 0.10, 0.60, 0.30),
    ):
        ramp({f"R_Amp_{lead}": -1.0}, margin, width, gain)

    # Five regional T-wave rules. Flat T waves receive a little evidence,
    # with a bounded increase for inversion. T abnormalities also occur
    # without MI, so these gains are much smaller than the QRS gains.
    for leads, flat_threshold, width, gain in (
        (inferior,        0.015, 0.20, 0.30),
        (anterior_t,      0.040, 0.28, 0.30),
        (anterolateral_t, 0.030, 0.28, 0.30),
        (lateral,        0.015, 0.23, 0.30),
        (high_lateral,   0.000, 0.20, 0.15),
    ):
        ramp(combine((-1.0, lead_mean("T_Amp", leads))),
             -flat_threshold, width, gain)

    # Four ST rules. These Gaussian-fit measurements have substantial
    # normal offsets: use the supplied marginal medians to center the
    # contrasts, particularly the normally positive anterior ST values.
    st_medians = {
        "I": 0.000, "II": -0.030, "III": -0.050, "aVR": 0.020,
        "aVL": 0.025, "aVF": -0.040, "V1": 0.255, "V2": 0.230,
        "V3": 0.165, "V4": 0.070, "V5": 0.000, "V6": -0.030,
    }

    def st_rule(lead_coefficients, margin, width, gain):
        terms = lead_mean("ST_Elev", lead_coefficients)
        center = sum(weight * st_medians[lead]
                     for lead, weight in lead_coefficients)
        ramp(terms, center + margin, width, gain)

    # Inferior elevation with a high-lateral reciprocal component.
    st_rule((("II", 0.35), ("III", 0.20), ("aVF", 0.45),
             ("I", -0.20), ("aVL", -0.30)), 0.14, 0.40, 0.50)
    # Anterior elevation above its relatively high toolbox baseline.
    st_rule((("V2", 0.30), ("V3", 0.40), ("V4", 0.30),
             ("II", -0.15), ("aVF", -0.15)), 0.20, 0.45, 0.45)
    # Lateral elevation with inferior reciprocal changes.
    st_rule((("I", 0.25), ("aVL", 0.20), ("V5", 0.30), ("V6", 0.25),
             ("III", -0.20), ("aVF", -0.20)), 0.14, 0.40, 0.40)
    # Subendocardial injury is included in the target: allow diffuse
    # depression, with a small aVR-elevation contribution.
    st_rule((("I", -0.15), ("II", -0.15), ("V4", -0.20),
             ("V5", -0.25), ("V6", -0.25), ("aVR", 0.25)),
            0.12, 0.35, 0.35)

    # Posterior mirror pattern: positive main right-precordial complexes,
    # anterior ST depression, and upright T waves provide weak evidence.
    ramp({"R_Amp_V1": 0.25, "R_Amp_V2": 0.20,
          "ST_Elev_V1": -0.50, "ST_Elev_V2": -0.50,
          "T_Amp_V1": 0.05, "T_Amp_V2": 0.05},
         0.12, 0.55, 0.40)

    # Additional modest support when inferior QRS and repolarization
    # abnormalities agree. An isolated T change contributes little here.
    ramp(combine((1.0, q_evidence(inferior)),
                 (-0.40, lead_mean("T_Amp", inferior))),
         0.025, 0.15, 0.50)

    # Two modest confounder penalties. The released global QRS duration
    # has median 160 ms, so applying a textbook 120-ms cutoff is unsuitable.
    # High dominant precordial voltage can create small r/S ratios and
    # secondary ST/T changes. Neither penalty excludes a scar pattern.
    ramp({"QRS_Dur_Global": 1.0}, 185.0, 45.0, -0.80)
    ramp({"R_Amp_V2": -1.0, "R_Amp_V5": 1.0}, 4.0, 2.0, -0.55)

    # P-wave descriptors, heart-axis category numbers, and nonspecific
    # rate/interval measurements have no direct contributions.
    if len(rows) != 64:
        raise AssertionError("The hand-written model must have 64 hidden units")
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    b[positive] = -1.50  # Decision offset only; does not affect ranking.
    W2 = np.zeros((2, len(rows)), dtype=np.float64)
    W2[positive] = np.asarray(gains, dtype=np.float64)
    return {
        "W0": W0,
        "b": b,
        "W1": np.stack(rows),
        "b1": np.asarray(biases, dtype=np.float64),
        "W2": W2,
    }
