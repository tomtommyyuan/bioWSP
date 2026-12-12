import numpy as np


def build(features, classes):
    """Compile manually specified laminar evidence into one ReLU layer.

    All coefficients below are biological judgments, not fitted estimates.
    The input is already log-normalized; no preprocessing is needed.
    """
    labels = ("L1", "L2", "L3", "L4", "L5", "L6", "WM")
    if len(classes) != len(labels) or set(classes) != set(labels):
        raise ValueError("Expected L1, L2, L3, L4, L5, L6, and WM")
    gene_index = {gene: i for i, gene in enumerate(features)}
    class_index = {label: i for i, label in enumerate(classes)}
    w0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    biases = {"L1": 0.15, "L2": -0.10, "L3": 0.20, "L4": -0.15,
              "L5": -0.05, "L6": -0.20, "WM": -1.35}
    b = np.array([biases[label] for label in classes], dtype=np.float32)
    hidden_rows, hidden_biases, output_columns = [], [], []

    def output_vector(effects):
        result = np.zeros(len(classes), dtype=np.float32)
        for label, value in effects.items():
            result[class_index[label]] = value
        return result

    def input_vector(terms):
        result = np.zeros(len(features), dtype=np.float32)
        for gene, value in terms.items():
            if gene in gene_index:
                result[gene_index[gene]] += value
        return result

    def hinge(terms, threshold, effects):
        hidden_rows.append(input_vector(terms))
        hidden_biases.append(-threshold)
        output_columns.append(output_vector(effects))

    def marker(gene, cap, effects):
        # effect * min(x_gene / cap, 1), exact for nonnegative inputs.
        # The cap preserves detection evidence without letting a highly
        # expressed transcript dominate a mixed-cell Visium spot.
        if gene not in gene_index:
            return
        scaled = {label: value / cap for label, value in effects.items()}
        w0[:, gene_index[gene]] += output_vector(scaled)
        hinge({gene: 1.0}, cap,
              {label: -value for label, value in scaled.items()})

    # Superficial interneurons: useful in L1, but not exclusive to it.
    marker("RELN", 3.0, {"L1": 0.90, "L2": 0.15, "L6": 0.05})
    marker("NDNF", 2.5, {"L1": 0.40, "L2": 0.05})
    marker("CXCL14", 3.0, {"L1": 0.50, "L2": 0.10})
    marker("LAMP5", 3.0, {"L1": 0.25, "L2": 0.12})
    marker("CPLX3", 3.0, {"L1": 0.25, "L6": 0.15})

    # L2 and upper IT neurons. Shared L2/L3 genes support both layers.
    marker("HPCAL1", 3.0, {"L2": 1.15, "L3": 0.20, "L4": 0.10})
    marker("CUX2", 2.5, {"L2": 0.85, "L3": 0.55, "L4": 0.15,
                         "L5": -0.18, "L6": -0.25, "WM": -0.10})
    marker("CALB1", 3.0, {"L2": 0.65, "L3": 0.30, "L4": 0.05,
                          "L5": 0.10})
    marker("CALB2", 3.0, {"L1": 0.15, "L2": 0.40, "L3": 0.10})
    marker("LINC00507", 2.5, {"L2": 0.65, "L3": 0.55,
                             "L5": -0.15, "L6": -0.20, "WM": -0.10})
    marker("CBLN2", 3.0, {"L2": 0.50, "L3": 0.35, "L4": 0.10})

    # L3 pyramidal populations. Neurofilaments carry only weak evidence,
    # since they also occur in large deep-layer projection neurons.
    marker("FREM3", 2.5, {"L1": -0.15, "L2": 0.15, "L3": 1.60,
                          "L4": 0.10, "L5": 0.15, "L6": -0.20,
                          "WM": -0.15})
    marker("CARTPT", 3.0, {"L2": 0.20, "L3": 1.00, "L4": 0.15})
    marker("SCN3B", 3.5, {"L2": 0.15, "L3": 0.40, "L4": 0.20})
    marker("RASGRF2", 3.0, {"L2": 0.25, "L3": 0.45, "L4": 0.15})
    marker("NEFH", 4.0, {"L3": 0.40, "L4": 0.15, "L5": 0.35,
                         "L6": 0.10})
    marker("NEFM", 4.5, {"L3": 0.30, "L4": 0.15, "L5": 0.25,
                         "L6": 0.05})
    marker("CUX1", 2.5, {"L2": 0.20, "L3": 0.25, "L4": 0.25})

    # Granular/middle cortex. RORB alone is not exclusive to layer 4.
    marker("RORB", 2.5, {"L1": -0.25, "L2": -0.15, "L3": 0.20,
                         "L4": 1.60, "L5": 0.30, "L6": 0.05})
    marker("TRABD2A", 2.5, {"L3": 0.15, "L4": 1.40, "L5": 0.10})
    marker("RPRM", 2.5, {"L4": 0.60, "L5": 0.20, "L6": 0.05})
    marker("SCN4B", 3.0, {"L3": 0.25, "L4": 0.50, "L5": 0.10})

    # L5: PCP4 is also one of the genes used during manual annotation.
    # Deep projection-neuron transcription factors provide independent
    # support; their overlap with L6 is represented explicitly.
    marker("PCP4", 3.5, {"L1": -0.20, "L2": -0.20, "L3": -0.15,
                         "L4": -0.10, "L5": 1.70, "L6": 0.35})
    marker("FEZF2", 2.5, {"L2": -0.15, "L3": -0.10, "L4": -0.10,
                          "L5": 1.00, "L6": 0.20})
    marker("BCL11B", 2.5, {"L5": 0.55, "L6": 0.25})
    marker("ETV1", 2.5, {"L5": 0.45, "L6": 0.10})
    marker("HTR2C", 2.5, {"L5": 0.65, "L6": 0.05})
    marker("CRYM", 3.5, {"L5": 0.65, "L6": 0.35})

    # L6 includes IT, corticothalamic, and sparse subplate-like populations.
    marker("KRT17", 2.5, {"L1": -0.05, "L2": -0.10, "L3": -0.10,
                          "L4": -0.10, "L5": -0.10, "L6": 1.40})
    marker("TLE4", 2.5, {"L2": -0.20, "L3": -0.20, "L4": -0.10,
                         "L5": -0.15, "L6": 1.00})
    marker("FOXP2", 2.5, {"L2": -0.15, "L3": -0.15, "L4": -0.10,
                          "L5": -0.05, "L6": 0.80})
    marker("SYT6", 3.0, {"L5": 0.10, "L6": 1.00})
    marker("THEMIS", 2.5, {"L5": 0.10, "L6": 0.65})
    marker("TBR1", 2.5, {"L5": 0.10, "L6": 0.45})
    marker("SEMA3E", 2.5, {"L5": 0.30, "L6": 0.35})
    marker("SULF2", 3.0, {"L5": 0.30, "L6": 0.35})
    marker("NTNG2", 3.0, {"L5": 0.15, "L6": 0.40})
    marker("CTGF", 3.0, {"L6": 0.60, "WM": 0.10})

    # Astrocytes / glia limitans. These are supporting L1 evidence, not
    # sufficient on their own to distinguish cortical depth.
    marker("AQP4", 4.0, {"L1": 1.25, "WM": 0.05})
    marker("GFAP", 3.5, {"L1": 0.85, "WM": 0.10})
    marker("GJA1", 3.0, {"L1": 0.60, "WM": 0.05})
    marker("AGT", 3.0, {"L1": 0.50, "WM": 0.10})
    marker("SLC1A3", 3.0, {"L1": 0.30})
    marker("ALDH1L1", 2.5, {"L1": 0.25})
    marker("CLU", 5.0, {"L1": 0.25, "WM": 0.05})
    marker("SPARCL1", 4.0, {"L1": 0.15})

    # Mature oligodendrocytes / myelin: use multiple genes, with larger
    # caps on abundant MBP and PLP1. Small L6 effects reflect deep cortical
    # myelination without equating every oligodendrocyte with white matter.
    marker("MBP", 6.0, {"L1": -0.15, "L6": 0.06, "WM": 1.40})
    marker("PLP1", 5.0, {"L1": -0.12, "L6": 0.08, "WM": 1.15})
    marker("MOBP", 4.0, {"L1": -0.10, "L6": 0.10, "WM": 1.20})
    marker("MOG", 3.0, {"L1": -0.06, "L6": 0.04, "WM": 0.55})
    marker("MAG", 3.0, {"L1": -0.05, "L6": 0.04, "WM": 0.45})
    marker("CLDN11", 3.0, {"L1": -0.05, "WM": 0.40})
    marker("OPALIN", 2.5, {"WM": 0.30})
    marker("MAL", 3.0, {"WM": 0.30})
    marker("CNP", 3.5, {"WM": 0.30})
    marker("UGT8", 2.5, {"WM": 0.25})

    # A broad neuronal score makes glial transcripts less compelling in
    # neuron-rich gray matter. Saturating the score protects neuronal L1
    # spots and white-matter spots with some neuronal neuropil.
    neuronal = {"SNAP25": 0.22, "SYT1": 0.18, "SLC17A7": 0.20,
                "CAMK2A": 0.15, "NRGN": 0.15, "RBFOX3": 0.05,
                "MAP2": 0.05}
    neuronal_effects = {"L1": -0.50, "WM": -0.40}
    w0 += np.outer(output_vector(neuronal_effects), input_vector(neuronal))
    hinge(neuronal, 4.5, {"L1": 0.50, "WM": 0.40})

    myelin = {"MBP": 0.24, "PLP1": 0.21, "MOBP": 0.16,
              "MOG": 0.10, "MAG": 0.08, "CLDN11": 0.07,
              "OPALIN": 0.05, "MAL": 0.05, "CNP": 0.04}
    astrocyte = {"AQP4": 0.35, "GFAP": 0.20, "GJA1": 0.15,
                 "AGT": 0.15, "SLC1A3": 0.10, "ALDH1L1": 0.05}

    def contrast(*weighted_modules):
        terms = {}
        for scale, module in weighted_modules:
            for gene, value in module.items():
                terms[gene] = terms.get(gene, 0.0) + scale * value
        return terms

    def bounded_ramp(terms, lower, upper, effects):
        # Two ReLUs give effect * clip(score-lower, 0, upper-lower).
        hinge(terms, lower, effects)
        hinge(terms, upper, {label: -value for label, value in effects.items()})

    # Extra support requires glial expression relative to neuronal signal.
    # These ramps are bounded too: no module can produce runaway logits.
    bounded_ramp(contrast((1.0, myelin), (-0.35, neuronal)),
                 0.75, 2.25, {"WM": 0.65})
    bounded_ramp(contrast((1.0, astrocyte), (-0.30, neuronal),
                          (-0.15, myelin)),
                 0.50, 1.75, {"L1": 0.45})

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError("Hidden layer exceeds the model's size limit")
    return {"W0": w0, "b": b,
            "W1": np.stack(hidden_rows),
            "b1": np.asarray(hidden_biases, dtype=np.float32),
            "W2": np.stack(output_columns, axis=1)}
