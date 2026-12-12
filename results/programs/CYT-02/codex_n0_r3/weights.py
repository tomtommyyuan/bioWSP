"""Hand-written immunophenotype gates for the 13-marker marrow panel.

No observations, fitted parameters, or class-frequency priors are used. A gate
is a clipped linear ramp in asinh(signal / 5) units. Each class score is the
negative sum of its weighted gate violations; the closest phenotype wins.
"""

import numpy as np


# (gate name, measured marker, start of transition, end of transition).
# The two endpoints express uncertainty around a manually chosen threshold.
_GATES = (
    ("leukocyte", "CD45", 1.20, 2.70),
    ("CD45_bright", "CD45", 2.80, 4.20),
    ("RA", "CD45RA", 1.00, 2.20),
    ("B", "CD19", 0.65, 1.75),
    ("CD11b", "CD11b", 0.70, 1.90),
    ("CD11b_high", "CD11b", 2.60, 3.80),
    ("CD4", "CD4", 0.70, 1.90),
    ("CD8", "CD8", 0.80, 2.10),
    ("progenitor", "CD34", 0.65, 1.75),
    ("CD20", "CD20", 0.80, 2.00),
    ("myeloid", "CD33", 0.70, 1.80),
    ("CD33_bright", "CD33", 2.40, 3.60),
    ("CD123", "CD123", 0.50, 1.40),
    ("CD123_bright", "CD123", 1.80, 3.00),
    ("CD38", "CD38", 0.80, 1.80),
    ("CD38_mid", "CD38", 1.80, 2.80),
    ("CD38_high", "CD38", 3.00, 4.00),
    ("CD38_extreme", "CD38", 4.40, 5.40),
    ("CD90", "CD90", 0.60, 1.50),
    ("T", "CD3", 0.80, 2.00),
)

_PROGENITORS = ("HSC", "MPP", "CMP", "GMP", "MEP")
_B_CELLS = (
    "Pre-B_I", "Pre-B_II", "Immature_B", "Mature_CD38mid_B", "Mature_CD38lo_B"
)
_T_CELLS = ("Naive_CD4+_T", "Mature_CD4+_T", "Naive_CD8+_T", "Mature_CD8+_T")
_MONOCYTES = ("CD11b-_Monocyte", "CD11bmid_Monocyte", "CD11bhi_Monocyte")
_OTHER = ("Plasma_cell", "NK", "Plasmacytoid_DC", "Myelocyte", "Erythroblast", "Megakaryocyte")


def build(features, classes):
    """Return deterministic arrays, respecting the supplied marker/class order."""
    feature_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    required_features = {gate[1] for gate in _GATES}
    required_classes = set(_PROGENITORS + _B_CELLS + _T_CELLS + _MONOCYTES + _OTHER)
    if len(features) != 13 or set(features) != required_features:
        raise ValueError("Expected the 13 named surface markers in TASK.md")
    if len(classes) != 23 or set(classes) != required_classes:
        raise ValueError("Expected the 23 named populations in TASK.md")

    gate_index = {gate[0]: i for i, gate in enumerate(_GATES)}
    # A score has the form b + coefficient @ clipped_gates.
    coefficient = np.zeros((len(classes), len(_GATES)), dtype=np.float64)
    bias = np.zeros(len(classes), dtype=np.float64)

    def positive(population, gate, strength):
        """Subtract strength * (1 - gate)."""
        row = class_index[population]
        bias[row] -= strength
        coefficient[row, gate_index[gate]] += strength

    def negative(population, gate, strength):
        """Subtract strength * gate."""
        coefficient[class_index[population], gate_index[gate]] -= strength

    # Dominant lineage evidence. CD19 and CD34 can coexist in pre-B I cells;
    # CD33 is allowed on early myeloid progenitors. Plasma cells may lose CD19.
    myeloid_cells = ("Myelocyte",) + _MONOCYTES
    early_cells = _PROGENITORS + ("Pre-B_I",)
    for population in classes:
        if population in _T_CELLS:
            positive(population, "T", 7.5)
        else:
            negative(population, "T", 7.5)

        if population in _B_CELLS:
            positive(population, "B", 7.0)
        elif population != "Plasma_cell":
            negative(population, "B", 7.0)

        if population not in _B_CELLS:
            negative(population, "CD20", 2.5)

        if population in early_cells:
            positive(population, "progenitor", 6.0)
        else:
            negative(population, "progenitor", 5.5)

        if population not in myeloid_cells + _PROGENITORS + ("Plasmacytoid_DC",):
            negative(population, "myeloid", 4.5)
        if population not in myeloid_cells + _T_CELLS + ("NK",):
            negative(population, "CD11b", 1.5)

    # CD34+ progenitors: CD38 separates primitive from committed cells;
    # CD90 separates HSC/MPP, and CD45RA/CD123 separate CMP/GMP/MEP.
    for population in _PROGENITORS:
        positive(population, "leukocyte", 0.6)
        negative(population, "CD11b", 0.5)
        negative(population, "CD4", 0.6)
        negative(population, "CD8", 0.6)

    for population in ("HSC", "MPP"):
        negative(population, "CD38", 4.2)
        negative(population, "RA", 2.0)
    positive("HSC", "CD90", 2.8)
    negative("MPP", "CD90", 2.8)

    for population in ("CMP", "GMP", "MEP"):
        positive(population, "CD38", 4.2)
        negative(population, "CD90", 0.4)
    negative("CMP", "RA", 3.0)
    positive("CMP", "CD123", 2.8)
    positive("CMP", "myeloid", 0.5)
    positive("GMP", "RA", 3.0)
    positive("GMP", "CD123", 2.0)
    positive("GMP", "myeloid", 0.6)
    negative("MEP", "RA", 3.0)
    negative("MEP", "CD123", 2.8)

    # B-cell development: loss of CD34, acquisition of CD20, then declining
    # CD38. The upper CD38 gate distinguishes plasma cells from pre-B II.
    for population in _B_CELLS:
        positive(population, "leukocyte", 0.6)
        negative(population, "CD4", 0.5)
        negative(population, "CD8", 0.5)

    negative("Pre-B_I", "CD20", 2.8)
    positive("Pre-B_I", "CD38_high", 1.8)
    negative("Pre-B_II", "CD20", 3.4)
    positive("Pre-B_II", "CD38_high", 2.8)
    negative("Pre-B_II", "CD38_extreme", 3.5)

    for population in ("Immature_B", "Mature_CD38mid_B", "Mature_CD38lo_B"):
        positive(population, "CD20", 3.4)
    positive("Immature_B", "CD38_high", 3.6)
    negative("Immature_B", "CD38_extreme", 0.5)
    positive("Mature_CD38mid_B", "CD38_mid", 3.6)
    negative("Mature_CD38mid_B", "CD38_high", 3.6)
    negative("Mature_CD38lo_B", "CD38_mid", 3.6)

    positive("Plasma_cell", "CD38_extreme", 7.0)
    negative("Plasma_cell", "CD20", 1.5)
    negative("Plasma_cell", "CD45_bright", 1.0)
    negative("Plasma_cell", "RA", 1.5)
    negative("Plasma_cell", "CD4", 1.0)
    negative("Plasma_cell", "CD8", 1.0)

    # The T-cell pairs use identical lineage rules and opposite CD45RA gates.
    for population in _T_CELLS:
        positive(population, "leukocyte", 1.2)
        if "CD4+" in population:
            positive(population, "CD4", 3.0)
            negative(population, "CD8", 2.0)
        else:
            positive(population, "CD8", 3.0)
            negative(population, "CD4", 2.0)
        if population.startswith("Naive_"):
            positive(population, "RA", 3.0)
        else:
            negative(population, "RA", 3.0)

    # NK has no direct CD56/CD16 measurement in this panel. Use the residual
    # CD45-bright, CD45RA+ phenotype, with modest support from CD11b; CD8 varies.
    positive("NK", "leukocyte", 2.5)
    positive("NK", "CD45_bright", 1.0)
    positive("NK", "RA", 3.0)
    positive("NK", "CD11b", 1.2)
    negative("NK", "CD4", 3.0)
    negative("NK", "CD38_extreme", 1.0)

    positive("Plasmacytoid_DC", "leukocyte", 1.2)
    positive("Plasmacytoid_DC", "CD123_bright", 5.0)
    positive("Plasmacytoid_DC", "CD4", 2.0)
    positive("Plasmacytoid_DC", "RA", 2.0)
    positive("Plasmacytoid_DC", "CD38", 0.8)
    negative("Plasmacytoid_DC", "CD11b", 1.5)
    negative("Plasmacytoid_DC", "CD33_bright", 1.5)
    negative("Plasmacytoid_DC", "CD8", 1.5)

    # CD33 identifies myeloid cells. CD4 and brighter CD45 favor monocytes
    # over granulocytic precursors; CD11b then selects the monocyte stage.
    for population in myeloid_cells:
        positive(population, "myeloid", 6.0)
        negative(population, "RA", 0.4)
        negative(population, "CD8", 1.0)
        negative(population, "CD123_bright", 0.8)

    positive("Myelocyte", "leukocyte", 0.6)
    positive("Myelocyte", "CD38", 0.6)
    negative("Myelocyte", "CD4", 2.2)
    negative("Myelocyte", "CD45_bright", 1.4)
    negative("Myelocyte", "CD11b_high", 0.5)

    for population in _MONOCYTES:
        positive(population, "leukocyte", 1.2)
        positive(population, "CD45_bright", 1.4)
        positive(population, "CD33_bright", 1.0)
        positive(population, "CD4", 2.2)
    negative("CD11b-_Monocyte", "CD11b", 3.8)
    positive("CD11bmid_Monocyte", "CD11b", 3.8)
    negative("CD11bmid_Monocyte", "CD11b_high", 3.8)
    positive("CD11bhi_Monocyte", "CD11b_high", 3.8)

    # With no erythroid or megakaryocyte-specific marker, these are residual
    # lineage-negative, CD45-low phenotypes, split mainly by CD38 expression.
    for population in ("Erythroblast", "Megakaryocyte"):
        negative(population, "leukocyte", 4.0)
        negative(population, "RA", 1.0)
        negative(population, "CD11b", 0.5)
        negative(population, "CD4", 2.0)
        negative(population, "CD8", 2.0)
        negative(population, "CD123", 1.5)
    positive("Erythroblast", "CD38", 3.2)
    negative("Erythroblast", "CD38_extreme", 2.5)
    negative("Megakaryocyte", "CD38", 3.2)

    # clip((x-lo)/(hi-lo), 0, 1) is exactly the difference of two ReLUs.
    hidden_count = 2 * len(_GATES)
    W1 = np.zeros((hidden_count, len(features)), dtype=np.float64)
    b1 = np.zeros(hidden_count, dtype=np.float64)
    W2 = np.zeros((len(classes), hidden_count), dtype=np.float64)
    for gate_number, (_, marker, lo, hi) in enumerate(_GATES):
        first = 2 * gate_number
        W1[first:first + 2, feature_index[marker]] = 1.0
        b1[first] = -lo
        b1[first + 1] = -hi
        W2[:, first] = coefficient[:, gate_number] / (hi - lo)
        W2[:, first + 1] = -W2[:, first]

    return {
        "W0": np.zeros((len(classes), len(features)), dtype=np.float64),
        "b": bias,
        "W1": W1,
        "b1": b1,
        "W2": W2,
    }
