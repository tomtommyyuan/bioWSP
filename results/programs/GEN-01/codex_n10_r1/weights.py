"""Hand-authored expression heuristics; no data access or fitted parameters."""

import numpy as np


def build(features, classes):
    """Return logits in the supplied feature and class order."""
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("haploinsufficient")
    negative = classes.index("dosage_sensitivity_unlikely")

    # Broad somatic expression is a weak proxy for pleiotropic gene function.
    # Correlated brain samples share a total neural weight; adult brain
    # expression can support, but cannot establish, developmental dosage roles.
    importance = np.full(len(features), 0.01, dtype=float)
    for name, i in idx.items():
        if name.startswith("log1p_tpm_brain_"):
            importance[i] = 0.03
    for tissue, weight in {
        "nerve_tibial": 0.05,
        "cells_cultured_fibroblasts": 0.04,
        "pituitary": 0.035,
        "testis": 0.005,
        "whole_blood": 0.005,
    }.items():
        importance[idx["log1p_tpm_" + tissue]] = weight
    importance /= importance.sum()

    W0 = np.zeros((len(classes), len(features)), dtype=float)
    W0[positive] = 2.0 * importance
    b = np.zeros(len(classes), dtype=float)
    # Rounded log prior odds from the class counts provided in TASK.md.
    b[positive] = 2.6
    W0[negative] = 0.0
    # Stop rewarding abundance above -0.5 standard deviations. This emphasizes
    # expression breadth and limits the influence of extreme tissue values.
    rows = list(np.eye(len(features), dtype=float))
    biases = [0.5] * len(features)
    effects = list(-2.0 * importance)

    # A restricted neural gene can be dosage sensitive without broad adult
    # expression. Give bounded credit for enrichment in the central nervous
    # system, above a margin that avoids rewarding small tissue differences.
    neural = np.array([name.startswith("log1p_tpm_brain_") for name in features])
    contrast = neural.astype(float) / neural.sum()
    contrast -= (~neural).astype(float) / (~neural).sum()
    rows.extend([contrast, contrast.copy()])
    biases.extend([-0.5, -2.0])
    effects.extend([0.6, -0.6])

    # Mesenchymal and peripheral nerve expression can retain evidence for
    # developmental regulators whose adult central-neural signal is weaker.
    support = np.zeros(len(features), dtype=bool)
    for tissue in ("cells_cultured_fibroblasts", "nerve_tibial"):
        support[idx["log1p_tpm_" + tissue]] = True
    contrast = support.astype(float) / support.sum()
    contrast -= (~support).astype(float) / (~support).sum()
    rows.extend([contrast, contrast.copy()])
    biases.extend([-0.5, -2.0])
    effects.extend([0.4, -0.4])

    W1 = np.asarray(rows, dtype=float)
    b1 = np.asarray(biases, dtype=float)
    W2 = np.zeros((len(classes), len(rows)), dtype=float)
    W2[positive] = effects
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
