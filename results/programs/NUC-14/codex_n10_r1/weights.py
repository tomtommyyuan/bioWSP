"""Hand-specified CTCF occupancy model; no data access or fitted parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    positive = classes.index("occupied")
    n = len(features)
    W0 = np.zeros((len(classes), n), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden, offsets, outputs = [], [], []

    def hinge(terms, bias, weight):
        row = np.zeros(n, dtype=np.float64)
        for name, value in terms.items():
            row[idx[name]] = value
        hidden.append(row)
        offsets.append(bias)
        outputs.append(weight)

    # Accessibility is necessary evidence for occupancy, with diminishing
    # returns at exceptionally strong hypersensitive regions.
    for name, value in {
        "dnase_motif": -0.5,
        "dnase_100bp": 5.5,
        "dnase_1kb": -1.5,
        "dnase_peak": 1.3,
        "dnase_peak_distance": -0.35,
    }.items():
        W0[positive, idx[name]] = value
    b[positive] = -2.5
    hinge({"dnase_100bp": 1.0}, -0.5, -1.5)
    hinge({"dnase_100bp": 1.0}, -1.5, -3.0)

    # Approximate, hand-written base preferences for the oriented CTCF core.
    # Rows begin at the motif's first base (offset -10).  These are biological
    # priors, not a matrix estimated from the task's sequences.
    preferences = np.asarray([
        [0.15, 0.35, 0.10, 0.40],
        [0.25, 0.15, 0.45, 0.15],
        [0.30, 0.05, 0.55, 0.10],
        [0.04, 0.90, 0.03, 0.03],
        [0.02, 0.94, 0.02, 0.02],
        [0.85, 0.03, 0.06, 0.06],
        [0.05, 0.60, 0.32, 0.03],
        [0.12, 0.48, 0.07, 0.33],
        [0.90, 0.025, 0.05, 0.025],
        [0.02, 0.02, 0.94, 0.02],
        [0.36, 0.02, 0.60, 0.02],
        [0.06, 0.03, 0.56, 0.35],
        [0.03, 0.02, 0.91, 0.04],
        [0.07, 0.025, 0.80, 0.105],
        [0.12, 0.79, 0.025, 0.065],
        [0.40, 0.025, 0.55, 0.025],
        [0.10, 0.52, 0.33, 0.05],
        [0.14, 0.35, 0.09, 0.42],
        [0.40, 0.20, 0.30, 0.10],
        [0.25, 0.25, 0.25, 0.25],
    ], dtype=np.float64)
    motif_weights = np.log(preferences / preferences.max(axis=1, keepdims=True))
    # The central zinc-finger recognition sequence is more trustworthy than
    # the weakly conserved ends of this approximate motif.
    motif_weights[:3] *= 0.35
    motif_weights[17:] *= 0.35
    motif_terms = {}
    for position, row in enumerate(motif_weights):
        for base, value in zip("ACGT", row):
            name = f"pos_{position - 10}_{base}"
            motif_terms[name] = value
            W0[positive, idx[name]] += 0.55 * value
    b[positive] += 4.0
    # For an already weak motif, additional substitutions add little evidence
    # against overlap with a nearby bound site's ChIP peak.
    hinge({name: -value for name, value in motif_terms.items()}, -12.0, 0.40)
    # High affinity is most informative in accessible chromatin.  Cap the
    # extra reward for a strong core by local DNase support, retaining a
    # smaller sequence contribution even where signal is very weak.
    gated_motif = dict(motif_terms)
    gated_motif["dnase_100bp"] = -8.0
    gated_motif["dnase_peak"] = -1.5
    hinge(gated_motif, 12.0, -0.40)

    # A nearby high-affinity CTCF motif can place a weak candidate inside the
    # same ChIP peak.  Scan adjacent nonoverlapping sites in both orientations;
    # each neuron rewards only a close match to the canonical sequence.
    complement = {"A": "T", "C": "G", "G": "C", "T": "A"}
    for displacement in tuple(range(-34, -19)) + tuple(range(20, 35)):
        for reverse in (False, True):
            terms = {}
            for position, row in enumerate(motif_weights):
                offset = displacement + (9 - position if reverse else position - 10)
                for base, value in zip("ACGT", row):
                    observed = complement[base] if reverse else base
                    terms[f"pos_{offset}_{observed}"] = value
            hinge(terms, 6.0, 0.15)

    W2 = np.zeros((len(classes), len(hidden)), dtype=np.float64)
    W2[positive] = outputs
    return {"W0": W0, "b": b, "W1": np.asarray(hidden),
            "b1": np.asarray(offsets), "W2": W2}
