"""Hand-specified fecal lipid score; no fitting or external inputs."""

import numpy as np


# Total contribution per biological group, not per measured species.
# These are qualitative biological priors, not estimated effect sizes.
_GROUP_WEIGHTS = (
    ("cholesterol_sulfate", 0.70),
    ("ceramide_c16", 0.30),
    ("other_ceramide", 0.05),
    ("glucosylceramide", 0.35),
    ("sphingomyelin", 0.85),
    ("dihydrosphingomyelin", 0.15),
    ("diacyl_pc", 0.80),
    ("ether_pc", 0.20),
    ("diacyl_pe", 0.30),
    ("ether_pe", 0.10),
    ("cholesteryl_ester", 0.25),
    ("diacylglycerol", 0.10),
    ("triacylglycerol", -0.15),
)

# Modest within-family preferences for common mammalian membrane species.
# Unresolved annotations remain a single measurement and enter only once.
_RELATIVE_WEIGHTS = {
    "Cer(d18:1/18:0)": 0.50,
    "SM(d18:1/16:0)": 1.30,
    "SM(d18:1/24:1) + SM(d18:2/24:0)": 1.20,
    "SM(d17:1/16:0) + SM(d18:1/15:0)": 0.40,
    "SM(d18:1/17:0)": 0.40,
    "PC(16:0/16:0)": 1.25,
    "PC(16:0/18:0)": 1.10,
    "PC(16:0/18:1)": 1.40,
    "PC(18:0/18:1)": 1.20,
    "PC(16:0/20:5)": 0.50,
    "PC(16:0/22:6)": 0.50,
    "PC(16:0/17:0)": 0.50,
    "PE(16:0/16:1)": 0.50,
    "CE(18:1)": 1.20,
    "CE(18:2)": 1.20,
    "CE(20:5)": 0.50,
    "CE(22:5)": 0.50,
    "CE(22:6)": 0.50,
}


def _group(name):
    """Assign each input by its deposited chemical annotation."""
    if name == "Cholesterol sulfate":
        return "cholesterol_sulfate"
    if name == "Cer(d18:1/16:0)":
        return "ceramide_c16"
    if name.startswith("Cer("):
        return "other_ceramide"
    if name.startswith("GlcCer("):
        return "glucosylceramide"
    if name.startswith("SM(d18:0/"):
        return "dihydrosphingomyelin"
    if name.startswith("SM("):
        return "sphingomyelin"
    if name.startswith(("PC(O-", "PC(P-")):
        return "ether_pc"
    if name.startswith("PC("):
        return "diacyl_pc"
    if name.startswith(("PE(O-", "PE(P-")):
        return "ether_pe"
    if name.startswith("PE("):
        return "diacyl_pe"
    if name.startswith("CE("):
        return "cholesteryl_ester"
    if name.startswith("DG("):
        return "diacylglycerol"
    if name.startswith("TG("):
        return "triacylglycerol"
    if name == "MG(18:0/0:0/0:0)":
        # A lone fecal monoacylglycerol has too little diagnostic specificity.
        return None
    raise ValueError("Unrecognized lipid annotation: " + name)


def build(features, classes):
    """Return deterministic float64 arrays in the requested class/feature order.

    For each group, z is a weighted mean of its standardized abundances.
    Its contribution is c * soft_limit(z), with
      soft_limit(z) = z - 0.85*relu(z-1.5) + 0.85*relu(-z-1.5).
    Thus extreme group abundances retain a positive slope of 0.15.
    The hidden layer represents this formula exactly with 26 ReLU units.
    """
    features = list(features)
    classes = list(classes)
    if len(features) != 127 or len(set(features)) != 127:
        raise ValueError("Expected 127 unique lipid features")
    if len(classes) != 2 or set(classes) != {"ctrl_or_aa", "crc"}:
        raise ValueError("Expected ctrl_or_aa and crc classes")

    n = len(features)
    group_vectors = {name: np.zeros(n, dtype=np.float64)
                     for name, _ in _GROUP_WEIGHTS}
    for i, feature in enumerate(features):
        group = _group(feature)
        if group is not None:
            group_vectors[group][i] = _RELATIVE_WEIGHTS.get(feature, 1.0)

    score_linear = np.zeros(n, dtype=np.float64)
    hidden_vectors = []
    hidden_biases = []
    hidden_coefficients = []
    for group, coefficient in _GROUP_WEIGHTS:
        vector = group_vectors[group]
        total = vector.sum()
        if total <= 0:
            raise ValueError("Missing lipid group: " + group)
        vector = vector / total
        score_linear += coefficient * vector
        hidden_vectors.extend((vector, -vector))
        hidden_biases.extend((-1.5, -1.5))
        hidden_coefficients.extend((-0.85 * coefficient, 0.85 * coefficient))

    # The supplied class counts give only a reference intercept, not calibration.
    # Advanced adenomas are included in the 68 negatives.
    intercept = float(np.log(37.0 / 68.0))
    class_sign = np.empty(2, dtype=np.float64)
    class_sign[classes.index("crc")] = 0.5
    class_sign[classes.index("ctrl_or_aa")] = -0.5

    return {
        "W0": class_sign[:, None] * score_linear[None, :],
        "b": class_sign * intercept,
        "W1": np.asarray(hidden_vectors, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": class_sign[:, None]
              * np.asarray(hidden_coefficients, dtype=np.float64)[None, :],
    }
