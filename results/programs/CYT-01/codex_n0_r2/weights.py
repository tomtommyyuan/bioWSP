import numpy as np


def build(features, classes):
    """Compile hand-written immunophenotype scores into a one-layer ReLU model.

    All cutoffs are heuristic asinh(signal / 5) values, not estimates from data.
    A pair of hidden units implements a bounded, graded marker gate:
        gate(x; lo, hi) = (relu(x - lo) - relu(x - hi)) / (hi - lo).
    No state, data access, randomness, optimization, or class-frequency prior is
    used. Marker and class order are resolved from the supplied names.
    """
    marker_index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}

    # The broad transition regions acknowledge that antibody brightness differs
    # between markers. Distinct CD123 gates separate dim progenitor expression
    # from the stronger expression on pDCs and basophils. Likewise, CD38 has a
    # progenitor-maturation gate and a separate plasma-cell brightness gate.
    gates = {
        "CD34": ("CD34", 0.45, 1.95),
        "CD38": ("CD38", 1.10, 2.90),
        "CD38_bright": ("CD38", 3.60, 5.60),
        "CD123": ("CD123", 0.40, 1.60),
        "CD123_bright": ("CD123", 0.90, 2.40),
        "CD19": ("CD19", 0.35, 1.75),
        "CD22": ("CD22", 0.45, 1.95),
        "CD20": ("CD20", 0.70, 2.50),
        "CD3": ("CD3", 0.50, 2.00),
        "CD4": ("CD4", 0.50, 2.10),
        "CD8": ("CD8", 0.50, 2.10),
        "CD7": ("CD7", 0.45, 1.95),
        "CD16": ("CD16", 0.45, 1.85),
        "HLA-DR": ("HLA-DR", 0.70, 2.30),
        "CD14": ("CD14", 0.60, 2.20),
        "CD64": ("CD64", 0.50, 2.00),
        "CD33": ("CD33", 0.50, 2.00),
        "CD11b": ("CD11b", 0.60, 2.20),
        "CD11c": ("CD11c", 0.60, 2.20),
        "CD117": ("CD117", 0.40, 1.80),
        "CD133": ("CD133", 0.40, 1.80),
        "CD45RA": ("CD45RA", 0.60, 2.20),
        "CD13": ("CD13", 0.50, 2.10),
    }
    gate_index = {name: i for i, name in enumerate(gates)}
    n_classes, n_features = len(classes), len(features)
    hidden = 2 * len(gates)
    W0 = np.zeros((n_classes, n_features), dtype=np.float64)
    b = np.zeros(n_classes, dtype=np.float64)
    W1 = np.zeros((hidden, n_features), dtype=np.float64)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = np.zeros((n_classes, hidden), dtype=np.float64)

    for name, (marker, lo, hi) in gates.items():
        j = 2 * gate_index[name]
        W1[j:j + 2, marker_index[marker]] = 1.0
        b1[j:j + 2] = (-lo, -hi)

    def add(class_name, intercept, terms):
        """Add a readable phenotype score, compiling each gate exactly."""
        row = class_index[class_name]
        b[row] += intercept
        for name, weight in terms.items():
            j = 2 * gate_index[name]
            _, lo, hi = gates[name]
            slope = weight / (hi - lo)
            W2[row, j] += slope
            W2[row, j + 1] -= slope

    # CD34 anchors the stem/progenitor compartment. CD117 and CD133 provide
    # modest support, but neither is compulsory. CD19 diverts B-committed
    # progenitors into the pro-B class despite their CD34 expression.
    stem = {
        "CD34": 7.0, "CD117": 0.5, "CD133": 0.35,
        "CD19": -5.0, "CD3": -4.0, "CD14": -3.5,
        "CD64": -2.0, "CD16": -2.0, "CD7": -1.0,
        "CD11c": -0.8,
    }
    for name in (
        "CD34+CD38lo_HSCs",
        "CD34+CD38+CD123-_HSPCs",
        "CD34+CD38+CD123+_HSPCs",
    ):
        add(name, -3.0, stem)
    add("CD34+CD38lo_HSCs", 1.2,
        {"CD38": -3.0, "CD45RA": -0.25, "CD123": -0.15})
    add("CD34+CD38+CD123-_HSPCs", -1.8,
        {"CD38": 3.0, "CD123": -2.8})
    add("CD34+CD38+CD123+_HSPCs", -4.6,
        {"CD38": 3.0, "CD123": 2.8})

    # CD19 is the main B-lineage anchor; CD22 is corroborating evidence.
    # CD34 separates pro-B from pre-B. CD20, with reduced CD38, favors mature B.
    b_lineage = {
        "CD19": 6.0, "CD22": 1.1, "CD3": -4.0,
        "CD14": -3.8, "CD64": -2.0, "CD16": -1.5, "CD7": -1.0,
    }
    for name in ("Pro_B_cells", "Pre_B_cells", "Mature_B_cells"):
        add(name, -2.5, b_lineage)
    add("Pro_B_cells", -0.8,
        {"CD34": 2.8, "CD38": 0.6, "CD20": -2.0,
         "CD123_bright": -0.6})
    add("Pre_B_cells", 2.0,
        {"CD34": -2.8, "CD38": 0.6, "CD20": -2.0,
         "CD123_bright": -0.6})
    add("Mature_B_cells", -0.6,
        {"CD34": -2.8, "CD20": 3.2, "CD38": -0.5})

    # Plasma cells may lose CD19 and CD22. Exceptionally bright CD38 and the
    # absence of CD20/CD34 and competing lineages therefore carry this score.
    add("Plasma_B_cells", -3.0, {
        "CD38_bright": 10.5, "CD19": 1.0, "CD22": 0.3,
        "CD20": -3.4, "CD34": -4.0, "CD3": -4.0,
        "CD14": -3.5, "CD64": -2.0, "CD7": -2.0,
        "CD123_bright": -2.5, "HLA-DR": -0.6, "CD33": -0.5,
    })

    # CD3 establishes T identity; CD4 versus CD8 resolves the two classes.
    t_lineage = {
        "CD3": 6.4, "CD7": 0.9, "CD19": -3.0,
        "CD14": -3.0, "CD34": -2.0, "CD64": -1.0,
    }
    for name in ("CD4_T_cells", "CD8_T_cells"):
        add(name, -3.0, t_lineage)
    add("CD4_T_cells", 0.0, {"CD4": 3.2, "CD8": -1.7})
    add("CD8_T_cells", 0.0, {"CD8": 3.2, "CD4": -1.7})

    # CD56 is not in this panel. CD7+ CD3- lymphocytes, with exclusion of B,
    # progenitor, monocytic, and CD123-bright phenotypes, support NK identity.
    # CD8 can be present on NK cells and is only weak supporting evidence.
    nk_lineage = {
        "CD7": 5.5, "CD8": 0.7, "CD11b": 0.6,
        "CD3": -4.0, "CD19": -4.0, "CD14": -3.8,
        "CD64": -2.0, "CD34": -3.0, "CD123_bright": -2.0,
        "CD4": -1.8,
    }
    for name in ("CD16-_NK_cells", "CD16+_NK_cells"):
        add(name, -1.8, nk_lineage)
    add("CD16-_NK_cells", 0.8, {"CD16": -2.0})
    add("CD16+_NK_cells", -1.2, {"CD16": 2.0})

    # pDCs and basophils share strong CD123 and lack other lineage anchors.
    # HLA-DR is the principal separator: positive for pDCs, negative for basos.
    # CD4 supports pDCs; CD33/CD13/CD11b provide modest basophil support.
    cd123_lineage = {
        "CD123_bright": 6.0, "CD45RA": 0.3,
        "CD34": -4.5, "CD3": -4.0, "CD19": -4.0,
        "CD14": -3.5, "CD64": -2.0, "CD7": -1.5, "CD16": -1.5,
    }
    for name in ("pDCs", "Basophils"):
        add(name, -3.0, cd123_lineage)
    add("pDCs", -1.5, {
        "HLA-DR": 4.0, "CD4": 0.8, "CD38": 0.25, "CD11c": -0.8,
    })
    add("Basophils", 1.5, {
        "HLA-DR": -4.0, "CD33": 0.6, "CD13": 0.35,
        "CD11b": 0.2, "CD117": -1.0, "CD11c": -0.8,
    })

    # Multiple myeloid markers allow both CD14-bright and CD14-dim monocytes.
    # CD16 is deliberately neither required nor excluded in this compartment.
    add("Monocytes", -3.0, {
        "CD14": 4.3, "CD64": 2.0, "CD33": 1.6,
        "CD11b": 1.0, "CD11c": 0.8, "HLA-DR": 0.4,
        "CD3": -3.0, "CD19": -3.0, "CD34": -2.0,
        "CD7": -1.0, "CD123_bright": -0.8,
    })

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
