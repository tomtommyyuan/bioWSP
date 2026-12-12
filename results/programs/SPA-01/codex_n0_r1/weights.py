import numpy as np


# All coefficients below are hand-specified biological heuristics. No expression
# data, fitted parameters, random numbers, or class-frequency estimates are used.
# A marker can support neighboring layers: adult human laminar expression is
# neither binary nor identical to expression in mouse cortex.
_MARKERS = {
    "L1": {
        "RELN": 0.62, "NDNF": 0.50, "CXCL14": 0.32, "LAMP5": 0.16,
        "CPLX3": 0.12, "FABP7": 0.14, "SPARCL1": 0.08,
        "IGFBP7": 0.06, "PTGDS": 0.08,
        "CUX2": -0.10, "RORB": -0.12, "FEZF2": -0.12,
        "TLE4": -0.15, "SYT6": -0.10,
    },
    "L2": {
        "HPCAL1": 0.62, "CUX2": 0.55, "LINC00507": 0.65,
        "CALB1": 0.40, "CBLN2": 0.35, "C1QL2": 0.38,
        "FREM3": 0.20, "CUX1": 0.12, "LAMP5": 0.10,
        "LTK": 0.12, "RELN": 0.08,
        "RORB": -0.32, "PCP4": -0.25, "FEZF2": -0.28,
        "BCL11B": -0.12, "TLE4": -0.30, "SYT6": -0.20,
        "FOXP2": -0.15, "NEFH": -0.12,
    },
    "L3": {
        "FREM3": 0.55, "CUX2": 0.42, "LINC00507": 0.48,
        "CBLN2": 0.42, "RASGRF2": 0.38, "ADCYAP1": 0.25,
        "NEFH": 0.25, "NEFM": 0.12, "HPCAL1": 0.20,
        "CUX1": 0.12, "CRYM": 0.08,
        "RORB": -0.12, "PCP4": -0.18, "FEZF2": -0.28,
        "TLE4": -0.30, "SYT6": -0.20, "FOXP2": -0.18,
        "CTGF": -0.10,
    },
    "L4": {
        "RORB": 1.10, "CUX2": 0.24, "CUX1": 0.16,
        "IL1RAPL2": 0.25, "TRPC3": 0.24, "RPRM": 0.18,
        "KCNH5": 0.16, "PDYN": 0.12,
        "LINC00507": -0.18, "CBLN2": -0.10,
        "NEFH": -0.10, "PCP4": -0.20, "FEZF2": -0.30,
        "TLE4": -0.32, "SYT6": -0.20, "FOXP2": -0.18,
    },
    "L5": {
        "PCP4": 0.95, "FEZF2": 0.85, "BCL11B": 0.45,
        "ETV1": 0.32, "CRYM": 0.28, "POU3F1": 0.22,
        "RBP4": 0.18, "NEFH": 0.10, "NEFM": 0.06,
        "KCNN2": 0.15, "SULF1": 0.10,
        "CUX2": -0.23, "LINC00507": -0.32, "CBLN2": -0.12,
        "TLE4": -0.32, "SYT6": -0.24, "FOXP2": -0.20,
    },
    "L6": {
        "TLE4": 0.90, "SYT6": 0.70, "FOXP2": 0.55,
        "TBR1": 0.40, "THEMIS": 0.35, "SULF1": 0.30,
        "CRYM": 0.25, "TSHZ2": 0.24, "NTNG2": 0.22,
        "KCNK2": 0.20, "CTGF": 0.25, "NR4A2": 0.18,
        "CPLX3": 0.12, "OPRK1": 0.15, "PCP4": 0.08,
        "CUX2": -0.30, "LINC00507": -0.35, "CBLN2": -0.18,
        "RORB": -0.18, "FEZF2": -0.20,
    },
    "WM": {
        "MOBP": 0.13, "ERMN": 0.14, "OPALIN": 0.10,
        "APOD": 0.08, "ASPA": 0.10, "UGT8": 0.08,
        "CUX2": -0.14, "LINC00507": -0.12, "RORB": -0.14,
        "FEZF2": -0.12, "TLE4": -0.12,
    },
}

# Means of several genes are less sensitive to dropout than a single marker.
# These modules deliberately retain the magnitude of the supplied log1p input.
_NEURON = {
    "SLC17A7": 0.24, "CAMK2A": 0.20, "SNAP25": 0.18,
    "SYT1": 0.14, "NRGN": 0.10, "STMN2": 0.07, "RBFOX3": 0.07,
}
_MYELIN = {
    "MBP": 0.30, "PLP1": 0.25, "MOBP": 0.18, "MOG": 0.07,
    "MAG": 0.05, "CNP": 0.05, "CLDN11": 0.04, "MAL": 0.03,
    "OPALIN": 0.03,
}
_ASTROCYTE = {
    "AQP4": 0.26, "GFAP": 0.22, "SLC1A3": 0.12, "GJA1": 0.10,
    "ALDH1L1": 0.08, "GLUL": 0.08, "SOX9": 0.07, "HEPACAM": 0.07,
}
_PIAL = {
    "COL1A1": 0.25, "COL1A2": 0.25, "DCN": 0.20,
    "LUM": 0.15, "COL3A1": 0.15,
}

# For these direct marker terms, x - relu(x - cap) = min(x, cap).
# Caps are in natural-log expression units, not transcript counts. They limit
# single-gene outliers without discarding differences at ordinary expression.
_CAPS = {
    "RELN": 3.0, "NDNF": 2.5, "CXCL14": 2.5, "LAMP5": 3.0,
    "CPLX3": 3.0, "FABP7": 3.0, "HPCAL1": 3.5, "CUX2": 3.0,
    "LINC00507": 2.5, "CALB1": 3.0, "CBLN2": 3.0, "C1QL2": 2.5,
    "FREM3": 3.0, "CUX1": 2.5, "LTK": 2.5, "RORB": 3.0,
    "PCP4": 3.8, "FEZF2": 2.8, "BCL11B": 3.0, "TLE4": 3.0,
    "SYT6": 3.0, "FOXP2": 2.8, "NEFH": 3.5, "NEFM": 4.0,
    "RASGRF2": 3.0, "ADCYAP1": 2.8, "CRYM": 3.5, "CTGF": 2.5,
    "IL1RAPL2": 2.5, "TRPC3": 2.5, "RPRM": 2.5, "KCNH5": 2.5,
    "PDYN": 2.5, "ETV1": 2.5, "POU3F1": 2.5, "RBP4": 2.5,
    "KCNN2": 2.8, "SULF1": 3.0, "TBR1": 2.8, "THEMIS": 3.0,
    "TSHZ2": 2.5, "NTNG2": 3.0, "KCNK2": 2.5, "NR4A2": 2.5,
    "OPRK1": 2.5, "APOD": 4.5,
}


def build(features, classes):
    """Construct a fixed, sparse marker model; no I/O, randomness, or fitting."""
    expected = {"L1", "L2", "L3", "L4", "L5", "L6", "WM"}
    if len(classes) != 7 or set(classes) != expected:
        raise ValueError("Expected the seven labels L1, L2, L3, L4, L5, L6, WM")
    idx = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    n = len(features)
    w0 = np.zeros((7, n), dtype=np.float32)

    def vector(coefficients):
        result = np.zeros(n, dtype=np.float32)
        for gene, coefficient in coefficients.items():
            if gene in idx:
                result[idx[gene]] += coefficient
        return result

    def outputs(coefficients):
        return np.array([coefficients.get(c, 0.0) for c in classes], dtype=np.float32)

    for layer, markers in _MARKERS.items():
        w0[ci[layer]] = vector(markers)

    # The broad L3 profile is the modest default for evidence-poor neuronal
    # spots. Biases are hand-set decision offsets, not empirical class priors.
    b = outputs({"L1": 0.05, "L2": -0.25, "L3": 0.85, "L4": 0.15,
                 "L5": -0.15, "L6": -0.25, "WM": -1.50})
    hidden_rows, hidden_biases, hidden_outputs = [], [], []

    def hinge(row, bias, out):
        hidden_rows.append(row)
        hidden_biases.append(bias)
        hidden_outputs.append(out)

    # Save only the direct laminar coefficients in these cap units. The
    # following tissue-composition modules use the original input scale.
    for gene, cap in _CAPS.items():
        if gene in idx:
            row = vector({gene: 1.0})
            hinge(row, -cap, -w0[:, idx[gene]].copy())

    neuron = vector(_NEURON)
    myelin = vector(_MYELIN)
    astrocyte = vector(_ASTROCYTE)
    pial = vector(_PIAL)
    for module, effects in (
        (neuron, {"L1": -0.65, "L2": 0.18, "L3": 0.30, "L4": 0.18,
                  "L5": 0.22, "L6": 0.15, "WM": -0.50}),
        (myelin, {"L1": -0.35, "L2": -0.12, "L3": -0.10, "L4": -0.08,
                  "L5": 0.02, "L6": 0.18, "WM": 0.95}),
        (astrocyte, {"L1": 0.90, "L2": -0.03, "L3": -0.05,
                     "L4": -0.03, "L5": -0.03, "L6": -0.02, "WM": 0.05}),
        (pial, {"L1": 0.30}),
    ):
        w0 += outputs(effects)[:, None] * module[None, :]

    # White matter requires myelin relative to neuronal expression. Modest
    # myelin in deep gray matter alone should not receive this extra support.
    hinge(myelin - 0.60 * neuron, -1.20,
          outputs({"WM": 2.10, "L1": -0.25, "L2": -0.15,
                   "L3": -0.15, "L4": -0.15, "L5": -0.10}))
    # Astrocyte-rich, neuron-poor marginal layer and pial tissue.
    hinge(astrocyte - 0.45 * neuron, -0.80, outputs({"L1": 1.25}))
    hinge(-neuron, 2.00, outputs({"L1": 0.35, "WM": 0.15}))

    superficial = vector({"HPCAL1": 0.40, "CALB1": 0.20, "C1QL2": 0.16,
                          "LINC00507": 0.14, "CUX2": 0.10})
    large_pyramidal = vector({"NEFH": 0.40, "NEFM": 0.15,
                             "FREM3": 0.25, "RASGRF2": 0.20})
    hinge(superficial - 0.35 * large_pyramidal, -0.65,
          outputs({"L2": 0.80}))
    hinge(large_pyramidal - 0.25 * superficial, -0.30,
          outputs({"L3": 0.50}))

    hinge(vector({"RORB": 0.70, "CUX2": 0.10, "TRPC3": 0.20,
                  "PCP4": -0.25, "FEZF2": -0.20,
                  "CBLN2": -0.20, "TLE4": -0.20}),
          -0.65, outputs({"L4": 0.70}))
    hinge(vector({"PCP4": 0.55, "FEZF2": 0.25, "BCL11B": 0.20,
                  "TLE4": -0.30, "SYT6": -0.20, "CUX2": -0.20}),
          -0.70, outputs({"L5": 0.70}))
    hinge(vector({"TLE4": 0.45, "SYT6": 0.30, "FOXP2": 0.25,
                  "THEMIS": 0.15, "CUX2": -0.15, "FEZF2": -0.25}),
          -0.40, outputs({"L6": 0.65}))

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError("Hidden layer must have between 1 and 64 units")
    return {
        "W0": w0,
        "b": b,
        "W1": np.stack(hidden_rows).astype(np.float32),
        "b1": np.array(hidden_biases, dtype=np.float32),
        "W2": np.stack(hidden_outputs, axis=1).astype(np.float32),
    }
