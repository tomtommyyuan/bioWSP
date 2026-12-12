"""Hand-written immunophenotype scores; no learned parameters or data access."""

import numpy as np


def build(features, classes):
    """Compile bounded, soft marker gates into the requested ReLU model.

    Each rule subtracts a penalty for disagreement with an immunophenotype.
    A positive rule costs w * (1 - gate); a negative rule costs w * gate.
    gate(x) = clip((x - lower) / (upper - lower), 0, 1).
    All cutoffs are constants in asinh(signal / 5) units.
    """
    feature_index = {name: i for i, name in enumerate(features)}

    # Threshold bands allow uncertainty in absolute antibody intensities.
    # Multiple bands on a marker express maturation stages, not extra inputs.
    bands = {
        "CD45+": ("CD45", 0.4, 1.7),
        "CD45_bright": ("CD45", 2.0, 3.5),
        "CD45RA+": ("CD45RA", 0.5, 1.9),
        "CD45RA_naive": ("CD45RA", 1.4, 2.8),
        "CD19+": ("CD19", 0.5, 2.0),
        "CD11b+": ("CD11b", 0.5, 1.9),
        "CD11b_high": ("CD11b", 2.7, 4.1),
        "CD4+": ("CD4", 0.4, 1.8),
        "CD8+": ("CD8", 0.6, 2.2),
        "CD34+": ("CD34", 0.5, 1.9),
        "CD20+": ("CD20", 0.5, 2.0),
        "CD33+": ("CD33", 0.5, 2.0),
        "CD123+": ("CD123", 0.35, 1.65),
        "CD123_high": ("CD123", 1.7, 3.1),
        "CD38+": ("CD38", 0.6, 1.8),
        "CD38_progenitor": ("CD38", 1.0, 2.2),
        "CD38_mid": ("CD38", 1.3, 2.5),
        "CD38_high": ("CD38", 2.7, 3.9),
        "CD38_extreme": ("CD38", 4.0, 5.2),
        "CD90+": ("CD90", 0.3, 1.5),
        "CD3+": ("CD3", 0.6, 2.2),
    }

    # Major lineage conflicts carry more weight than secondary maturation
    # markers. A class overrides or drops defaults that its lineage can express.
    absent_defaults = {
        "CD3+": (0, 9.0),
        "CD19+": (0, 7.0),
        "CD20+": (0, 3.0),
        "CD34+": (0, 7.0),
        "CD33+": (0, 5.0),
        "CD11b+": (0, 2.0),
        "CD4+": (0, 2.0),
        "CD8+": (0, 2.0),
        "CD123_high": (0, 2.0),
    }
    rules = {}

    def population(name, overrides, omit=()):
        rule = dict(absent_defaults)
        for signal in omit:
            rule.pop(signal, None)
        rule.update(overrides)
        rules[name] = rule
        return rule

    # CD34+ progenitors: CD38 separates primitive from committed cells;
    # CD90 separates HSC/MPP; CD45RA and CD123 separate CMP/GMP/MEP.
    for name in ("HSC", "MPP", "CMP", "GMP", "MEP"):
        rule = population(
            name,
            {
                "CD34+": (1, 10.0),
                "CD11b+": (0, 3.0),
                "CD45+": (1, 1.0),
            },
            omit=("CD33+",),
        )
        if name in ("HSC", "MPP"):
            rule.update({
                "CD38_progenitor": (0, 6.0),
                "CD45RA+": (0, 5.0),
                "CD90+": (int(name == "HSC"), 4.0),
            })
        else:
            rule.update({
                "CD38_progenitor": (1, 6.0),
                "CD90+": (0, 1.5),
                "CD45RA+": (int(name == "GMP"), 5.0),
                "CD123+": (int(name != "MEP"), 4.0),
            })
            if name == "MEP":
                rule["CD33+"] = (0, 1.0)

    # B-cell maturation: CD34 loss, CD20 acquisition, then CD38 loss.
    for name in (
        "Pre-B_I", "Pre-B_II", "Immature_B",
        "Mature_CD38mid_B", "Mature_CD38lo_B",
    ):
        rule = population(name, {
            "CD19+": (1, 9.0),
            "CD45+": (1, 1.5),
            "CD45RA+": (1, 1.0),
            "CD34+": (int(name == "Pre-B_I"), 7.0),
            "CD20+": (int(name not in ("Pre-B_I", "Pre-B_II")), 5.0),
            "CD38_extreme": (0, 2.0),
        })
        if name in ("Pre-B_I", "Pre-B_II"):
            rule["CD38_high"] = (1, 3.0)
        elif name == "Immature_B":
            rule["CD38_high"] = (1, 6.0)
        elif name == "Mature_CD38mid_B":
            rule["CD38_mid"] = (1, 6.0)
            rule["CD38_high"] = (0, 6.0)
        else:
            rule["CD38_mid"] = (0, 6.0)
            rule["CD38_high"] = (0, 6.0)

    # Plasma cells can retain or lose CD19; very bright CD38 and loss of
    # CD20/CD45RA are more useful than a mandatory CD19 state.
    population("Plasma_cell", {
        "CD38_extreme": (1, 8.0),
        "CD38_high": (1, 2.0),
        "CD20+": (0, 5.0),
        "CD45RA+": (0, 3.0),
        "CD45_bright": (0, 0.5),
        "CD11b+": (0, 3.0),
    }, omit=("CD19+",))

    # CD45RA marks the naive gates. CD38 is deliberately unconstrained:
    # activation and age can change its intensity within T-cell populations.
    for lineage, other in (("CD4", "CD8"), ("CD8", "CD4")):
        for stage in ("Naive", "Mature"):
            population(f"{stage}_{lineage}+_T", {
                "CD3+": (1, 10.0),
                lineage + "+": (1, 7.0),
                other + "+": (0, 4.0),
                "CD45_bright": (1, 2.0),
                "CD45RA_naive": (int(stage == "Naive"), 5.0),
            }, omit=("CD11b+",))

    # No CD56/CD16 are available. NK is the bright-CD45/CD45RA lymphoid
    # phenotype lacking CD3 and CD19. CD8 and CD11b are allowed to vary.
    population("NK", {
        "CD45_bright": (1, 3.0),
        "CD45RA+": (1, 4.0),
        "CD4+": (0, 4.0),
        "CD123_high": (0, 3.0),
    }, omit=("CD8+", "CD11b+"))

    population("Plasmacytoid_DC", {
        "CD123_high": (1, 8.0),
        "CD4+": (1, 3.0),
        "CD45RA+": (1, 3.0),
        "CD45+": (1, 1.0),
        "CD33+": (0, 1.0),
        "CD11b+": (0, 4.0),
    })

    # Granulocytic maturation permits varying CD11b. Monocytic CD4 and
    # stronger CD45 distinguish monocytes; CD11b then defines their gates.
    for name in (
        "Myelocyte", "CD11b-_Monocyte",
        "CD11bmid_Monocyte", "CD11bhi_Monocyte",
    ):
        rule = population(name, {
            "CD33+": (1, 7.0),
            "CD45+": (1, 2.0),
            "CD45RA+": (0, 1.0),
        }, omit=("CD11b+",))
        if name == "Myelocyte":
            rule.update({
                "CD4+": (0, 4.0),
                "CD45_bright": (0, 1.0),
                "CD45RA+": (0, 2.0),
                "CD38+": (1, 1.0),
            })
        else:
            rule.update({
                "CD4+": (1, 3.5),
                "CD45_bright": (1, 2.5),
                "CD38+": (1, 0.5),
            })
            if name == "CD11b-_Monocyte":
                rule["CD11b+"] = (0, 6.0)
            elif name == "CD11bmid_Monocyte":
                rule["CD11b+"] = (1, 6.0)
                rule["CD11b_high"] = (0, 6.0)
            else:
                rule["CD11b_high"] = (1, 6.0)

    # These two assignments are less specific with this antibody panel.
    # Late erythroid cells have minimal CD45; megakaryocytic cells may retain
    # weak CD45/CD38, without mature lymphoid or myeloid lineage markers.
    population("Erythroblast", {
        "CD45+": (0, 4.0),
        "CD38_mid": (0, 2.0),
        "CD38_extreme": (0, 4.0),
        "CD11b+": (0, 3.0),
        "CD123_high": (0, 3.0),
    })
    population("Megakaryocyte", {
        "CD45+": (1, 2.0),
        "CD45_bright": (0, 2.0),
        "CD38+": (1, 1.0),
        "CD38_high": (0, 3.0),
        "CD11b+": (0, 3.0),
        "CD123_high": (0, 3.0),
    })

    missing_features = {marker for marker, _, _ in bands.values()} - set(features)
    if missing_features:
        raise ValueError(f"Missing markers: {sorted(missing_features)}")
    if len(feature_index) != len(features):
        raise ValueError("Feature names must be unique")
    if len(set(classes)) != len(classes) or set(classes) != set(rules):
        raise ValueError("Expected the 23 specified, unique population names")

    # clip((x-a)/(b-a), 0, 1) = (relu(x-a)-relu(x-b))/(b-a).
    # Sharing these 21 bands needs only 42 hidden units for all populations.
    n_hidden = 2 * len(bands)
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    W1 = np.zeros((n_hidden, len(features)), dtype=np.float64)
    b1 = np.zeros(n_hidden, dtype=np.float64)
    W2 = np.zeros((len(classes), n_hidden), dtype=np.float64)
    signal_index = {}
    for i, (signal, (marker, lower, upper)) in enumerate(bands.items()):
        j = 2 * i
        W1[j:j + 2, feature_index[marker]] = 1.0
        b1[j] = -lower
        b1[j + 1] = -upper
        signal_index[signal] = (j, 1.0 / (upper - lower))

    for row, name in enumerate(classes):
        for signal, (present, weight) in rules[name].items():
            j, scale = signal_index[signal]
            coefficient = weight if present else -weight
            b[row] -= weight * present
            W2[row, j] += coefficient * scale
            W2[row, j + 1] -= coefficient * scale

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
