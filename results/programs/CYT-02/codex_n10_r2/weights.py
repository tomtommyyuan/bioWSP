"""Handwritten, soft immunophenotypic gates; no learned parameters."""

import numpy as np


def build(features, classes):
    idx = {name: i for i, name in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)))
    b = np.zeros(len(classes))
    nodes = {}
    contributions = []

    def gate(name, marker, low=None, high=None, weight=1.0):
        """Subtract weighted distance outside an allowed marker interval."""
        c, m = ci[name], idx[marker]
        for threshold, lower in ((low, True), (high, False)):
            if threshold is None:
                continue
            key = (m, float(threshold))
            h = nodes.setdefault(key, len(nodes))
            contributions.append((c, h, -weight))
            if lower:
                # relu(t-x) = relu(x-t) - x + t.
                W0[c, m] += weight
                b[c] -= weight * threshold

    def absent(name, markers, weight=1.0):
        for marker in markers.split():
            gate(name, marker, high=1.2, weight=weight)

    # CD3 and the mutually exclusive co-receptors identify T lymphocytes.
    # CD45RA separates naive from antigen-experienced T cells.
    for co, other in (("CD4", "CD8"), ("CD8", "CD4")):
        for stage in ("Naive", "Mature"):
            name = f"{stage}_{co}+_T"
            gate(name, "CD3", low=2.5, weight=2.0)
            gate(name, "CD45", low=2.5, weight=0.6)
            gate(name, co, low=2.5, weight=1.5)
            absent(name, f"{other} CD19 CD20 CD33 CD34 CD123")
            if stage == "Naive":
                gate(name, "CD45RA", low=2.3, weight=1.4)
            else:
                gate(name, "CD45RA", high=2.3, weight=1.4)

    # B-cell development: CD34 loss, then CD20 gain and CD38 loss.
    b_cells = ("Pre-B_I", "Pre-B_II", "Immature_B", "Mature_CD38mid_B", "Mature_CD38lo_B")
    for name in b_cells:
        gate(name, "CD19", low=1.2 if name == "Immature_B" else (1.0 if name == "Pre-B_I" else 1.5), weight=2.0)
        if name == "Immature_B":
            gate(name, "CD45", low=1.2, weight=1.0)
        if name.startswith("Mature"):
            gate(name, "CD45RA", low=1.5, weight=0.8)
        absent(name, "CD3", weight=2.0)
        absent(name, "CD4 CD8 CD11b CD33 CD123", weight=0.5)
        if name == "Pre-B_I":
            gate(name, "CD34", low=2.4, weight=1.5)
        else:
            absent(name, "CD34", weight=1.5)
        if name in ("Pre-B_I", "Pre-B_II"):
            gate(name, "CD20", high=1.0, weight=1.3)
            gate(name, "CD38", low=3.5, high=6.5, weight=1.2)
        elif name == "Immature_B":
            gate(name, "CD20", high=0.6, weight=1.3)
            gate(name, "CD38", high=4.0, weight=1.2)
        else:
            gate(name, "CD20", low=1.0 if name == "Mature_CD38mid_B" else 0.6, weight=1.3)
            if name == "Mature_CD38mid_B":
                gate(name, "CD38", low=4.5, high=6.5, weight=1.2)
            else:
                gate(name, "CD38", high=4.5, weight=1.2)

    name = "Plasma_cell"
    absent(name, "CD3 CD4 CD8 CD11b CD20 CD33 CD34 CD123")
    gate(name, "CD38", low=6.5, weight=2.5)
    gate(name, "CD45RA", high=1.2, weight=0.3)

    # Primitive and lineage-restricted CD34+ progenitors.
    for name in ("HSC", "MPP", "CMP", "GMP", "MEP"):
        absent(name, "CD3 CD4 CD20 CD11b" if name == "GMP" else "CD3 CD4 CD8 CD20 CD11b", weight=1.2)
        gate(name, "CD19", high=0.5, weight=2.0)
        gate(name, "CD34", low=2.2 if name in ("HSC", "MPP") else 2.0, weight=2.2)
        gate(name, "CD45", low=0.5 if name in ("HSC", "MPP") else 1.2, weight=1.0)
        if name in ("HSC", "MPP"):
            gate(name, "CD38", high=4.4, weight=1.5)
            gate(name, "CD45RA", high=1.5)
            if name == "HSC":
                gate(name, "CD90", low=0.5, weight=1.2)
            else:
                gate(name, "CD90", high=0.5, weight=1.2)
        else:
            gate(name, "CD38", low=4.4, weight=1.5)
            if name == "GMP":
                gate(name, "CD45RA", low=1.5, weight=1.3)
                gate(name, "CD8", low=1.2, weight=1.0)
            else:
                gate(name, "CD45RA", high=1.5, weight=1.3)
            if name == "MEP":
                gate(name, "CD123", low=1.0, weight=1.3)
                gate(name, "CD33", high=2.8, weight=1.5)
            elif name == "CMP":
                gate(name, "CD123", high=1.0, weight=1.3)
            else:
                gate(name, "CD123", low=1.0, weight=1.0)

    name = "NK"
    absent(name, "CD3 CD4 CD19 CD20 CD33 CD34 CD123", weight=1.2)
    absent(name, "CD3 CD19", weight=1.3)
    gate(name, "CD45", low=2.5)
    gate(name, "CD45RA", low=2.3, weight=1.2)

    name = "Plasmacytoid_DC"
    absent(name, "CD3 CD8 CD19 CD20 CD34 CD11b")
    gate(name, "CD123", low=3.8, weight=2.0)
    gate(name, "CD4", low=1.5, weight=2.0)
    gate(name, "CD33", low=1.5, weight=1.0)
    gate(name, "CD45RA", low=2.3)
    gate(name, "CD38", low=2.8, weight=0.5)

    for name in ("Myelocyte", "CD11b-_Monocyte", "CD11bmid_Monocyte", "CD11bhi_Monocyte"):
        absent(name, "CD3 CD8 CD19 CD20 CD34")
        if name != "Myelocyte":
            absent(name, "CD3 CD20 CD34", weight=1.0)
        absent(name, "CD19", weight=0.5 if name == "Myelocyte" else 2.0)
        if name == "Myelocyte":
            gate(name, "CD45RA", high=1.5, weight=1.5)
            gate(name, "CD123", high=1.5, weight=0.5)
            gate(name, "CD4", high=1.2, weight=0.5)
            gate(name, "CD11b", high=1.2)
            gate(name, "CD45", low=0.5, weight=1.5)
            # Granulocytic differentiation reduces CD33 relative to monocytes.
            gate(name, "CD33", low=0.5, high=2.8, weight=1.5)
        else:
            gate(name, "CD45", low=1.8, weight=0.5)
            gate(name, "CD33", low=2.8, weight=1.8)
            gate(name, "CD4", low=1.2, weight=1.3)
            if name == "CD11b-_Monocyte":
                gate(name, "CD11b", high=1.0, weight=1.5)
            elif name == "CD11bmid_Monocyte":
                gate(name, "CD11b", low=1.0, high=2.3, weight=1.5)
            else:
                gate(name, "CD11b", low=2.3, weight=1.5)

    for name in ("Erythroblast", "Megakaryocyte"):
        absent(name, "CD3 CD4 CD8 CD19 CD20 CD11b CD33 CD34 CD123 CD45RA", weight=1.0)
        gate(name, "CD45", high=0.5, weight=2.0)

    # A weak, combined maturation signal is more robust than a single dim stain.
    maturation = {"CD38": 1.0, "CD90": 0.7, "CD45": 0.7, "CD33": 0.7}
    maturation_threshold = 1.0
    for marker, weight in maturation.items():
        W0[ci["Erythroblast"], idx[marker]] += weight
    b[ci["Erythroblast"]] -= maturation_threshold

    # Low-level CD19 is useful even before the mature B-cell programme.
    for name in classes:
        if name not in b_cells and name not in ("Plasma_cell", "NK"):
            gate(name, "CD19", high=0.5, weight=1.0)

    # The composite node follows all single-marker gates.
    composite_h = len(nodes)
    contributions.append((ci["Erythroblast"], composite_h, -1.0))
    contributions.append((ci["Megakaryocyte"], composite_h, -1.0))
    assert len(nodes) + 1 <= 64, len(nodes) + 1
    W1 = np.zeros((len(nodes) + 1, len(features)))
    b1 = np.zeros(len(nodes) + 1)
    W2 = np.zeros((len(classes), len(nodes) + 1))
    for (m, threshold), h in nodes.items():
        W1[h, m] = 1.0
        b1[h] = -threshold
    for marker, weight in maturation.items():
        W1[composite_h, idx[marker]] = weight
    b1[composite_h] = -maturation_threshold
    for c, h, value in contributions:
        W2[c, h] += value
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
