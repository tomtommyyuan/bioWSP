"""Hand-specified faecal lipid score; no parameter estimation or data access."""

import numpy as np


def build(features, classes):
    n = len(features)
    if n != 127 or set(classes) != {"ctrl_or_aa", "crc"}:
        raise ValueError("Unexpected feature count or classes")

    # Each coefficient applies to a class mean, so assay panel size does not
    # decide the importance of a pathway. These are biological priors.
    pathways = [
        ("cholesterol_sulfate", 0.00),
        ("CE", 1.00),
        ("SM", 0.00),
        ("GlcCer", 0.00),
        ("Cer", 0.00),
        ("PC", 0.00),
        ("ether_PC", 0.00),
        ("PE", 0.00),
        ("ether_PE", 0.00),
        ("DG", 0.00),
        ("TG", 0.00),
    ]

    def family(f):
        if f == "Cholesterol sulfate":
            return "cholesterol_sulfate"
        if f.startswith(("PC(O-", "PC(P-")):
            return "ether_PC"
        if f.startswith(("PE(O-", "PE(P-")):
            return "ether_PE"
        return f.split("(", 1)[0]

    families = [family(f) for f in features]
    w = np.zeros(n)
    hidden, offsets, output = [], [], []
    for name, strength in pathways:
        if strength == 0:
            continue
        mask = np.array([g == name for g in families], dtype=float)
        if name == "CE":
            # Give extra weight to abundant n-6 esters involved in membrane
            # turnover and the arachidonate inflammatory substrate pool.
            mask *= np.array([
                2.0 if f in {"CE(18:2)", "CE(20:4)"} else 1.0
                for f in features
            ])
        if not mask.any():
            raise ValueError("Missing lipid family: " + name)
        vector = mask / mask.sum()
        # Bound each pathway's contribution at +/- 1.5 standard units.
        # This limits the leverage of rare, very large faecal abundances.
        w += strength * vector
        hidden.extend([vector, -vector])
        offsets.extend([-1.5, -1.5])
        output.extend([-strength, strength])

    W0 = np.zeros((2, n))
    b = np.zeros(2)
    W1 = np.array(hidden)
    b1 = np.array(offsets)
    W2 = np.zeros((2, len(hidden)))
    cancer = classes.index("crc")
    W0[cancer] = w
    W2[cancer] = output
    b[cancer] = np.log(37.0 / 68.0)
    return dict(W0=W0, b=b, W1=W1, b1=b1, W2=W2)
