"""Hand-set serum N-glycome contrasts for HCC versus cirrhosis.

No patient observations, fitted parameters, or external resources are used.
The ReLU residual implements bounded biological contrasts exactly.
"""

import numpy as np


def _glycan(hexose, hexnac, fucose=0, sialic=0):
    name = f"Hex({hexose})HexNAc({hexnac})"
    if fucose:
        name += f"dHex({fucose})"
    if sialic:
        name += f"NeuAc[+13.0316]({sialic})"
    return name


# Each pool has total weight one. Sialylation states are pooled to reduce
# dependence on any single peak or on the extent of terminal sialylation.
_TRI_F = (
    (_glycan(6, 5, 1, 3), 0.50),
    (_glycan(6, 5, 1, 2), 0.30),
    (_glycan(6, 5, 1, 1), 0.20),
)
_TRI_NONF = (
    (_glycan(6, 5, 0, 3), 0.50),
    (_glycan(6, 5, 0, 2), 0.30),
    (_glycan(6, 5, 0, 1), 0.20),
)
# These compositions are compatible with bisected biantennary structures;
# composition alone cannot exclude undergalactosylated triantennary isomers.
_BISECT_F = (
    (_glycan(5, 5, 1, 2), 0.50),
    (_glycan(5, 5, 1, 1), 0.30),
    (_glycan(5, 5, 1, 0), 0.20),
)
_TETRA_F = (
    (_glycan(7, 6, 1, 4), 0.50),
    (_glycan(7, 6, 1, 3), 0.35),
    (_glycan(7, 6, 1, 2), 0.15),
)
_TETRA_NONF = (
    (_glycan(7, 6, 0, 4), 0.50),
    (_glycan(7, 6, 0, 3), 0.35),
    (_glycan(7, 6, 0, 2), 0.15),
)
_BI_F = (
    (_glycan(5, 4, 1, 2), 0.65),
    (_glycan(5, 4, 1, 1), 0.35),
)
_BI_NONF = (
    (_glycan(5, 4, 0, 2), 0.65),
    (_glycan(5, 4, 0, 1), 0.35),
)
_BI_REFERENCE = (
    (_glycan(5, 4, 1, 2), 0.30),
    (_glycan(5, 4, 0, 2), 0.30),
    (_glycan(5, 4, 1, 1), 0.20),
    (_glycan(5, 4, 0, 1), 0.20),
)


def _half_each(first, second):
    return tuple((name, 0.5 * value) for name, value in first + second)


# (name, score coefficient, positive pool, negative pool).
# These are biological priors, not estimates of observed effect sizes.
_CHANNELS = (
    ("fucosylated triantennary versus bisected", 1.25,
     _TRI_F, _BISECT_F),
    ("matched triantennary fucosylation", 0.65,
     _TRI_F, _TRI_NONF),
    ("additional triantennary fucose", 0.55,
     ((_glycan(6, 5, 2, 3), 1.00),),
     ((_glycan(6, 5, 1, 3), 0.50), (_glycan(6, 5, 0, 3), 0.50))),
    ("tetraantennary versus biantennary", 0.45,
     _half_each(_TETRA_F, _TETRA_NONF), _BI_REFERENCE),
    ("matched tetraantennary fucosylation", 0.30,
     _TETRA_F, _TETRA_NONF),
    ("matched biantennary fucosylation", 0.20,
     _BI_F, _BI_NONF),
    ("triantennary versus biantennary", 0.35,
     _half_each(_TRI_F, _TRI_NONF), _BI_REFERENCE),
    ("less asialo bisecting-compatible material", 0.15,
     ((_glycan(3, 4, 1), 0.35), (_glycan(4, 4, 1), 0.40),
      (_glycan(5, 4, 1), 0.25)),
     ((_glycan(3, 5, 1), 0.35), (_glycan(4, 5, 1), 0.40),
      (_glycan(5, 5, 1), 0.25))),
)

_CONTRAST_LIMIT = 2.5
# Disclosed class counts supply a fixed prior, not a fitted decision threshold.
_PRIOR_LOG_ODDS = float(np.log(310.0 / 112.0))


def build(features, classes):
    """Return the specified linear-plus-ReLU model in the supplied name order."""
    feature_names = list(features)
    class_names = list(classes)
    if len(feature_names) != 62 or len(set(feature_names)) != 62:
        raise ValueError("Expected 62 distinct glycan compositions")
    if len(class_names) != 2 or set(class_names) != {"lc", "hcc"}:
        raise ValueError("Expected the classes lc and hcc")

    idx = {name: i for i, name in enumerate(feature_names)}
    contrasts = np.zeros((len(_CHANNELS), len(feature_names)), dtype=np.float64)
    coefficients = np.array([channel[1] for channel in _CHANNELS], dtype=np.float64)
    for row, (_, _, positive, negative) in enumerate(_CHANNELS):
        for sign, pool in ((1.0, positive), (-1.0, negative)):
            for name, value in pool:
                if name not in idx:
                    raise ValueError(f"Required glycan composition is absent: {name}")
                contrasts[row, idx[name]] += sign * value

    # clip(z, -t, t) = z - relu(z-t) + relu(-z-t).
    # Thus score = prior + coefficients @ clip(contrasts @ x, -t, t).
    # Eight contrasts need only sixteen hidden units.
    linear_score = coefficients @ contrasts
    residual_score = np.concatenate((-coefficients, coefficients))
    W0 = np.zeros((2, len(feature_names)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W1 = np.concatenate((contrasts, -contrasts), axis=0)
    b1 = np.full(2 * len(_CHANNELS), -_CONTRAST_LIMIT, dtype=np.float64)
    W2 = np.zeros((2, 2 * len(_CHANNELS)), dtype=np.float64)

    for class_name, sign in (("lc", -0.5), ("hcc", 0.5)):
        row = class_names.index(class_name)
        W0[row] = sign * linear_score
        b[row] = sign * _PRIOR_LOG_ODDS
        W2[row] = sign * residual_score

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
