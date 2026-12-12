import numpy as np


# Each coefficient is a manually chosen biological prior per standardized
# metabolite. Development comparisons selected the release interpretation;
# no coefficient was estimated by regression or another fitting procedure.
# Unlisted features deliberately receive zero weight.
COEFFICIENTS = {
    # Proteolytic release can exceed tissue uptake and hepatic clearance.
    "Glutamine": 0.55,
    "Histidine": 0.50,
    "Tryptophan": 0.45,
    "Valine": 0.40,
    "Leucine": 0.28,
    "Isoleucine": 0.28,
    "Alanine": 0.20,
    "Asparagine": 0.12,
    "Lysine": 0.12,
    "Threonine": 0.12,
    "Glycine": 0.10,
    "Serine": 0.10,
}

def build(features, classes):
    """Build a fixed metabolic-prior score without loading or fitting data."""
    if len(features) != 63 or len(set(features)) != 63:
        raise ValueError("Expected 63 distinct metabolite names")
    if len(classes) != 2 or set(classes) != {"not_wasting", "wasting"}:
        raise ValueError("Expected the two wasting classes")
    index = {name: i for i, name in enumerate(features)}
    score_weights = np.zeros(len(features), dtype=np.float64)
    for name, coefficient in COEFFICIENTS.items():
        score_weights[index[name]] = coefficient
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    positive = classes.index("wasting")
    negative = classes.index("not_wasting")
    W0[positive] = 0.5 * score_weights
    W0[negative] = -0.5 * score_weights
    # The stated training prevalence informs only the constant intercept.
    prior_log_odds = np.log(31.0 / 16.0)
    b[positive] = 0.5 * prior_log_odds
    b[negative] = -0.5 * prior_log_odds
    return {"W0": W0, "b": b}
