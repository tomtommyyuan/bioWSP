"""Hand-specified fecal lipid score for CRC versus controls and adenomas.

Four membrane/sterol lipid families contribute equally weighted species within
each family. A ReLU correction reduces the influence of the long upper tails.
Coefficients are hand-written hypotheses, not fitted estimates; see FINAL.md
for the ten aggregate dev evaluations used to select this model.
"""

import numpy as np


def build(features, classes):
    if (len(features) != 127 or len(set(features)) != 127
            or len(classes) != 2 or set(classes) != {"ctrl_or_aa", "crc"}):
        raise ValueError("Unexpected feature count or classes")

    groups = {
        "cholesterol_sulfate": [],
        "ceramide": [],
        "glucosylceramide": [],
        "cholesteryl_ester": [],
        "pc": [],
        "ether_pc": [],
        "pe": [],
        "ether_pe": [],
        "sm": [],
        "dg": [],
        "tg": [],
    }
    for i, name in enumerate(features):
        if name == "Cholesterol sulfate":
            group = "cholesterol_sulfate"
        elif name.startswith("Cer("):
            group = "ceramide"
        elif name.startswith("GlcCer("):
            group = "glucosylceramide"
        elif name.startswith("CE("):
            group = "cholesteryl_ester"
        elif name.startswith(("PC(O-", "PC(P-")):
            group = "ether_pc"
        elif name.startswith("PC("):
            group = "pc"
        elif name.startswith(("PE(O-", "PE(P-")):
            group = "ether_pe"
        elif name.startswith("PE("):
            group = "pe"
        elif name.startswith("SM("):
            group = "sm"
        elif name.startswith("DG("):
            group = "dg"
        elif name.startswith("TG("):
            group = "tg"
        else:
            continue
        groups[group].append(i)

    # Total family weights, shared equally by their constituent species.
    # PC/ether lipids represent membrane remodeling and shedding; CE represents
    # cholesterol esterification/storage. Other families have zero weight.
    strength = {
        "cholesterol_sulfate": 0.00,
        "ceramide": 0.00,
        "glucosylceramide": 0.00,
        "cholesteryl_ester": 0.50,
        "pc": 1.00,
        "ether_pc": 0.50,
        "pe": 0.00,
        "ether_pe": 0.25,
        "sm": 0.00,
        "dg": 0.00,
        "tg": 0.00,
    }
    score_weights = np.zeros(len(features), dtype=np.float64)
    for group, indices in groups.items():
        if not indices:
            raise ValueError("Missing lipid group: " + group)
        score_weights[indices] = strength[group] / len(indices)

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    W0[classes.index("crc")] = score_weights
    b = np.zeros(2, dtype=np.float64)
    # Supplied training prevalence; does not change ranking or AUROC. This is
    # a heuristic offset, not probability calibration of the resulting score.
    b[classes.index("crc")] = np.log(37.0 / 68.0)
    # Compress each selected species above its standardized mean. The supplied
    # summaries show long upper tails; isolated large abundances should have
    # less influence than coordinated changes across membrane lipid species.
    # f(z) = z - 0.75 * relu(z): monotone, with upper-tail slope one quarter.
    selected = np.flatnonzero(score_weights)
    W1 = np.zeros((len(selected), len(features)), dtype=np.float64)
    W1[np.arange(len(selected)), selected] = 1.0
    b1 = np.zeros(len(selected), dtype=np.float64)
    W2 = np.zeros((2, len(selected)), dtype=np.float64)
    W2[classes.index("crc")] = -0.75 * score_weights[selected]
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
