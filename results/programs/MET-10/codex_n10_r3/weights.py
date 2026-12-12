import numpy as np


# Fixed biological priors. Entries weight family means, not individual samples.
FAMILY_WEIGHTS = {
    "Cer": 0.0,
    "Cholesterol sulfate": 0.0,
    "CE": 2.0,
    "GlcCer": 0.0,
    "PC": 0.3,
    "PE": 0.0,
    "DG": -0.3,
    "ether_PC": 0.0,
    "ether_PE": 0.0,
    "MG": 0.0,
    "SM": 0.3,
    "TG": -0.8,
}

# Oleate and linoleate are major cholesterol-storage acyl chains; arachidonate
# links ester pools to inflammatory lipid turnover. Omega-3 esters have a
# smaller prior because diet can contribute substantially to their variation.
CE_SPECIES_WEIGHTS = {
    "CE(18:1)": 2.0,
    "CE(18:2)": 2.0,
    "CE(20:2)": 1.0,
    "CE(20:4)": 1.5,
    "CE(20:5)": 0.5,
    "CE(22:4)": 1.0,
    "CE(22:5)": 0.5,
    "CE(22:6)": 0.5,
}


def family(name):
    if name == "Cholesterol sulfate":
        return name
    if name.startswith(("PC(O-", "PC(P-")):
        return "ether_PC"
    if name.startswith(("PE(O-", "PE(P-")):
        return "ether_PE"
    return name.split("(", 1)[0]


def build(features, classes):
    """Hand-set, family-balanced lipid score; no fitting or external inputs."""
    if len(features) != 127 or set(classes) != {"ctrl_or_aa", "crc"}:
        raise ValueError("Unexpected features or classes")
    groups = {}
    for i, name in enumerate(features):
        groups.setdefault(family(name), []).append(i)

    linear = np.zeros(len(features), dtype=float)
    hidden, output = [], []
    for name, coefficient in FAMILY_WEIGHTS.items():
        if coefficient == 0:
            continue
        group = groups[name]
        mean = np.zeros(len(features), dtype=float)
        if name == "CE":
            mean[group] = [CE_SPECIES_WEIGHTS[features[i]] for i in group]
            mean /= mean.sum()
        else:
            mean[group] = 1.0 / len(group)
        linear += coefficient * mean
        # Retain a quarter of the slope above one standardized unit.
        # This reduces the influence of rare, very high lipid abundances.
        if name == "CE":
            for i in group:
                species = np.zeros(len(features), dtype=float)
                species[i] = 1.0
                hidden.append(species)
                output.append(-0.75 * coefficient * mean[i])
        else:
            hidden.append(mean)
            output.append(-0.75 * coefficient)

    w0 = np.zeros((2, len(features)), dtype=float)
    w2 = np.zeros((2, len(hidden)), dtype=float)
    bias = np.zeros(2, dtype=float)
    positive, negative = classes.index("crc"), classes.index("ctrl_or_aa")
    w0[positive], w0[negative] = linear / 2.0, -linear / 2.0
    w2[positive], w2[negative] = np.array(output) / 2.0, -np.array(output) / 2.0
    bias[positive], bias[negative] = -0.3, 0.3
    return {"W0": w0, "b": bias, "W1": np.array(hidden),
            "b1": -np.ones(len(hidden)), "W2": w2}
