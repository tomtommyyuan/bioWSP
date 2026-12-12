"""Hand-specified fecal lipid score for CRC versus controls or adenomas.

No data are loaded and no parameters are estimated. Family coefficients are
biological priors, not measured effect sizes. See FINAL.md for the rationale.
"""

import numpy as np


def build(features, classes):
    """Return deterministic weights in the requested feature and class order."""
    features = tuple(features)
    classes = tuple(classes)
    if len(features) != 127 or len(set(features)) != len(features):
        raise ValueError("Expected 127 unique lipid feature names.")
    if len(classes) != 2 or set(classes) != {"ctrl_or_aa", "crc"}:
        raise ValueError("Expected the ctrl_or_aa and crc classes.")

    index = {name: i for i, name in enumerate(features)}
    n_features = len(features)

    def mean_vector(names):
        names = tuple(names)
        if not names:
            raise ValueError("A required lipid family is missing.")
        vector = np.zeros(n_features, dtype=np.float64)
        for name in names:
            vector[index[name]] = 1.0 / len(names)
        return vector

    def family(prefix):
        return tuple(name for name in features if name.startswith(prefix))

    def diacyl(prefix):
        return tuple(
            name for name in family(prefix)
            if not name.startswith((prefix + "O-", prefix + "P-"))
        )

    def ether(prefix):
        return tuple(
            name for name in features
            if name.startswith((prefix + "O-", prefix + "P-"))
        )

    cer16 = "Cer(d18:1/16:0)"
    cer18 = "Cer(d18:1/18:0)"
    longer_ceramides = tuple(
        name for name in family("Cer(") if name not in (cer16, cer18)
    )

    # Each coefficient applies to an average of standardized abundances.
    # Thus a large measured family does not receive more total weight simply
    # because the assay contains more species from that family. Unresolved
    # isomer mixtures stay intact; no unobserved isomer is assigned a value.
    #
    # Columns: member names, signed gain, lower hinge, upper hinge.
    blocks = (
        (("Cholesterol sulfate",), 1.25, -2.0, 2.0),
        (family("SM("), 0.85, -1.5, 1.5),
        (family("GlcCer("), 0.45, -1.5, 1.5),
        ((cer16,), 0.15, -1.5, 1.5),
        ((cer18,), -0.05, -1.5, 1.5),
        (longer_ceramides, -0.20, -1.5, 1.5),
        (diacyl("PC("), 0.75, -1.5, 1.5),
        (ether("PC("), 0.20, -1.5, 1.5),
        (diacyl("PE("), 0.20, -1.5, 1.5),
        (ether("PE("), 0.10, -1.5, 1.5),
        (family("CE("), 0.45, -1.5, 1.5),
        (family("DG("), 0.10, -1.5, 1.5),
        (family("TG("), -0.25, -1.5, 1.5),
    )

    # Keep 15% of the slope beyond either hinge. This reduces the influence
    # of extreme family abundances without flattening all high inputs into
    # ties. For a family average z, this is exactly
    # g(z) = z - 0.85*relu(z-upper) + 0.85*relu(lower-z).
    tail_slope = 0.15
    score_linear = np.zeros(n_features, dtype=np.float64)
    hidden_vectors = []
    hidden_biases = []
    hidden_gains = []
    for members, gain, lower, upper in blocks:
        vector = mean_vector(members)
        score_linear += gain * vector
        hidden_vectors.extend((vector, -vector))
        hidden_biases.extend((-upper, lower))
        hidden_gains.extend(
            (-(1.0 - tail_slope) * gain, (1.0 - tail_slope) * gain)
        )

    # MG(18:0) is deliberately unweighted: its stool concentration has no
    # sufficiently specific CRC direction in this biological prior.
    # The supplied class counts give an intercept at the standardized origin;
    # this is not a claim of probability calibration and does not affect AUROC.
    score_bias = np.log(37.0 / 68.0)

    # Symmetric logits make logits[crc] - logits[ctrl_or_aa] equal the score.
    # Class names, rather than fixed row numbers, determine the sign.
    orientation = np.array(
        [0.5 if name == "crc" else -0.5 for name in classes],
        dtype=np.float64,
    )
    return {
        "W0": orientation[:, None] * score_linear[None, :],
        "b": orientation * score_bias,
        "W1": np.stack(hidden_vectors),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": orientation[:, None]
        * np.asarray(hidden_gains, dtype=np.float64)[None, :],
    }
