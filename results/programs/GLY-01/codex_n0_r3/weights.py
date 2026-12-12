import numpy as np


def _composition(hexose, hexnac, fucose, sialic):
    name = f"Hex({hexose})HexNAc({hexnac})"
    if fucose:
        name += f"dHex({fucose})"
    if sialic:
        name += f"NeuAc[+13.0316]({sialic})"
    return name


# Each entry is (description, strength, composition contrasts). A composition
# contrast is (Hex, HexNAc, dHex, NeuAc, coefficient). All numbers are manual.
# Each contrast balances its positive and negative coefficients to avoid using
# a common increase in all standardized glycan abundances as cancer evidence.
_CONTRASTS = (
    (
        "fucosylated triantennary versus putatively bisected biantennary",
        1.00,
        (
            (6, 5, 1, 3, 0.45),
            (6, 5, 1, 2, 0.30),
            (6, 5, 1, 1, 0.15),
            (6, 5, 2, 3, 0.10),
            (5, 5, 1, 2, -0.35),
            (5, 5, 1, 1, -0.25),
            (5, 5, 1, 0, -0.20),
            (4, 5, 1, 0, -0.12),
            (3, 5, 1, 0, -0.08),
        ),
    ),
    (
        "highly branched versus biantennary complex glycans",
        0.65,
        (
            (7, 6, 1, 4, 0.18),
            (7, 6, 0, 4, 0.18),
            (7, 6, 1, 3, 0.12),
            (7, 6, 0, 3, 0.12),
            (7, 6, 1, 2, 0.05),
            (7, 6, 0, 2, 0.05),
            (6, 5, 1, 3, 0.10),
            (6, 5, 0, 3, 0.10),
            (6, 5, 1, 2, 0.05),
            (6, 5, 0, 2, 0.05),
            (5, 4, 0, 2, -0.35),
            (5, 4, 1, 2, -0.20),
            (5, 4, 0, 1, -0.15),
            (5, 4, 1, 1, -0.10),
            (5, 4, 1, 0, -0.10),
            (5, 4, 0, 0, -0.10),
        ),
    ),
    (
        "fucosylation within matched triantennary compositions",
        0.30,
        (
            (6, 5, 1, 3, 0.50),
            (6, 5, 1, 2, 0.30),
            (6, 5, 1, 1, 0.20),
            (6, 5, 0, 3, -0.50),
            (6, 5, 0, 2, -0.30),
            (6, 5, 0, 1, -0.20),
        ),
    ),
    (
        "fucosylation within matched biantennary compositions",
        0.30,
        (
            (5, 4, 1, 2, 0.55),
            (5, 4, 1, 1, 0.30),
            (5, 4, 1, 0, 0.15),
            (5, 4, 0, 2, -0.55),
            (5, 4, 0, 1, -0.30),
            (5, 4, 0, 0, -0.15),
        ),
    ),
    (
        "additional fucose, with little reliance on sparse biantennary peaks",
        0.20,
        (
            (6, 5, 2, 3, 0.80),
            (5, 4, 2, 1, 0.15),
            (5, 4, 2, 0, 0.05),
            (6, 5, 1, 3, -0.55),
            (6, 5, 0, 3, -0.20),
            (5, 4, 1, 1, -0.10),
            (5, 4, 1, 0, -0.05),
            (5, 4, 0, 1, -0.05),
            (5, 4, 0, 0, -0.05),
        ),
    ),
    (
        "fucosylation within matched tetraantennary compositions",
        0.15,
        (
            (7, 6, 1, 4, 0.50),
            (7, 6, 1, 3, 0.35),
            (7, 6, 1, 2, 0.15),
            (7, 6, 0, 4, -0.50),
            (7, 6, 0, 3, -0.35),
            (7, 6, 0, 2, -0.15),
        ),
    ),
    (
        "nonfucosylated triantennary versus putatively bisected biantennary",
        0.15,
        (
            (6, 5, 0, 3, 0.50),
            (6, 5, 0, 2, 0.30),
            (6, 5, 0, 1, 0.20),
            (5, 5, 0, 2, -0.50),
            (5, 5, 0, 1, -0.30),
            (5, 5, 0, 0, -0.20),
        ),
    ),
)


def build(features, classes):
    """Compile fixed biological contrasts into a bounded additive score.

    No patient data, fitting, randomness, or I/O is used. Composition labels
    suggest structural families but do not establish isomers or fucose linkage.
    Standardized-feature differences are contrasts, not literal area ratios.
    """
    features, classes = list(features), list(classes)
    if len(features) != 62 or len(set(features)) != 62:
        raise ValueError("Expected 62 unique glycan composition names")
    if len(classes) != 2 or set(classes) != {"lc", "hcc"}:
        raise ValueError("Expected the lc and hcc classes")
    idx = {name: i for i, name in enumerate(features)}
    lc, hcc = classes.index("lc"), classes.index("hcc")

    coefficient = np.zeros(len(features), dtype=np.float64)
    for _, strength, terms in _CONTRASTS:
        for hexose, hexnac, fucose, sialic, weight in terms:
            name = _composition(hexose, hexnac, fucose, sialic)
            coefficient[idx[name]] += strength * weight

    active = np.flatnonzero(coefficient)
    hidden_size = 2 * len(active)
    if not 1 <= hidden_size <= 64:
        raise ValueError("The fixed clipping layer must fit within 64 units")

    # score = log(310/112) + sum_j coefficient[j] * clip(x[j], -2.5, 2.5).
    # This fixed cap limits rare/imputed peaks and centre-specific outliers.
    # clip(t,-c,c) = t - relu(t-c) + relu(-t-c).
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    W0[hcc] = coefficient / 2.0
    W0[lc] = -coefficient / 2.0
    b = np.zeros(2, dtype=np.float64)
    prior_log_odds = np.log(310.0 / 112.0)
    b[hcc], b[lc] = prior_log_odds / 2.0, -prior_log_odds / 2.0

    W1 = np.zeros((hidden_size, len(features)), dtype=np.float64)
    b1 = np.full(hidden_size, -2.5, dtype=np.float64)
    W2 = np.zeros((2, hidden_size), dtype=np.float64)
    for k, j in enumerate(active):
        positive, negative = 2 * k, 2 * k + 1
        W1[positive, j], W1[negative, j] = 1.0, -1.0
        W2[hcc, positive] = -coefficient[j] / 2.0
        W2[hcc, negative] = coefficient[j] / 2.0
    W2[lc] = -W2[hcc]
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
