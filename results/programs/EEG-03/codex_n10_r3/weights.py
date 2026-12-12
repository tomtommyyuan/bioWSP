"""Ten physiology-based candidates, specified before any dev evaluation.

There is no training, parameter search, or access to observations here.
Each candidate tests a different anatomical or signal-processing assumption.
"""

import numpy as np


CANDIDATES = (
    "central_mu_erd",
    "spatial_mu_erd",
    "spatial_mu_beta_erd",
    "clipped_spatial_erd",
    "clipped_central_erd",
    "suppression_emphasis",
    "clipped_absolute",
    "erd_with_quarter_absolute",
    "erd_with_half_absolute",
    "erd_with_spectral_shape",
)

# The central pair overlies hand motor cortex; adjacent pairs contribute less.
SPATIAL = (("FC3", "FC4", 0.15), ("C3", "C4", 0.60), ("CP3", "CP4", 0.25))
CENTRAL = (("C3", "C4", 1.0),)
# Mu receives more weight because beta also changes bilaterally during imagery.
BANDS = (("mu", 1.0, 4.0), ("beta", 0.5, 3.0))


def build_model(features, classes, candidate):
    """Return fixed numpy weights; positive margin means right-fist imagery."""
    if candidate not in CANDIDATES:
        raise ValueError("Unknown candidate: " + candidate)
    if len(features) != 48 or len(set(features)) != 48:
        raise ValueError("Expected 48 distinct features")
    if len(classes) != 2 or set(classes) != {"left_fist", "right_fist"}:
        raise ValueError("Unexpected class names")

    idx = {name: i for i, name in enumerate(features)}
    linear = np.zeros(len(features), dtype=np.float64)
    hidden_rows, hidden_biases, hidden_outputs = [], [], []

    def coordinate(name):
        row = np.zeros(len(features), dtype=np.float64)
        row[idx[name]] = 1.0
        return row

    def hinge(row, bias, output):
        hidden_rows.append(row.copy())
        hidden_biases.append(bias)
        hidden_outputs.append(output)

    def add_clipped(row, weight, limit):
        # clip(z, -L, L) = z - relu(z-L) + relu(-z-L).
        linear[:] += weight * row
        hinge(row, -limit, -weight)
        hinge(-row, -limit, weight)

    def add_pairs(pairs, bands, suffix, scale=1.0, clipped=False):
        for band, band_weight, limit in bands:
            for left, right, site_weight in pairs:
                row = coordinate(f"{band}_{left}_minus_{right}_{suffix}")
                # Lower left-hemisphere power/change supports the right hand.
                weight = -scale * band_weight * site_weight
                if clipped:
                    add_clipped(row, weight, limit)
                else:
                    linear[:] += weight * row

    if candidate == "central_mu_erd":
        add_pairs(CENTRAL, BANDS[:1], "erd_db")
    elif candidate == "spatial_mu_erd":
        add_pairs(SPATIAL, BANDS[:1], "erd_db")
    elif candidate == "spatial_mu_beta_erd":
        add_pairs(SPATIAL, BANDS, "erd_db")
    elif candidate == "clipped_spatial_erd":
        add_pairs(SPATIAL, BANDS, "erd_db", clipped=True)
    elif candidate == "clipped_central_erd":
        add_pairs(CENTRAL, BANDS, "erd_db", clipped=True)
    elif candidate == "suppression_emphasis":
        # g(e) = -min(max(-e, 0), L) + 0.25*min(max(e, 0), L).
        # Desynchronisation contributes fully, synchronisation one quarter.
        # Per-site caps are broader than the interhemispheric contrast caps.
        for band, band_weight, _ in BANDS:
            limit = 6.0 if band == "mu" else 4.0
            for left, right, site_weight in SPATIAL:
                for site, sign in ((left, -1.0), (right, 1.0)):
                    row = coordinate(f"{band}_{site}_erd_db")
                    weight = sign * band_weight * site_weight
                    hinge(-row, 0.0, -weight)
                    hinge(-row, -limit, weight)
                    hinge(row, 0.0, 0.25 * weight)
                    hinge(row, -limit, -0.25 * weight)
    elif candidate == "clipped_absolute":
        add_pairs(SPATIAL, BANDS, "db", clipped=True)
    elif candidate in ("erd_with_quarter_absolute", "erd_with_half_absolute"):
        absolute_share = 0.25 if candidate == "erd_with_quarter_absolute" else 0.5
        add_pairs(SPATIAL, BANDS, "erd_db", 1.0 - absolute_share, clipped=True)
        add_pairs(SPATIAL, BANDS, "db", absolute_share, clipped=True)
    elif candidate == "erd_with_spectral_shape":
        add_pairs(SPATIAL, BANDS, "erd_db", 0.75, clipped=True)
        for left, right, site_weight in SPATIAL:
            # Mu/beta power ratio in dB removes shared broadband gain offsets.
            row = coordinate(f"mu_{left}_minus_{right}_db")
            row -= coordinate(f"beta_{left}_minus_{right}_db")
            add_clipped(row, -0.25 * site_weight, 4.0)

    class_sign = np.array([
        -0.5 if name == "left_fist" else 0.5 for name in classes
    ])
    result = {"W0": class_sign[:, None] * linear[None, :],
              "b": np.zeros(2, dtype=np.float64)}
    if hidden_rows:
        result.update(W1=np.stack(hidden_rows),
                      b1=np.array(hidden_biases, dtype=np.float64),
                      W2=class_sign[:, None] * np.array(hidden_outputs)[None, :])
    return result


def build(features, classes):
    """Final model: candidate 9, selected by dev balanced accuracy.

    All candidate constants were specified before the first dev evaluation.
    Returns a deterministic model with 24 ReLU units and no fitted parameters.
    """
    return build_model(features, classes, "erd_with_half_absolute")
