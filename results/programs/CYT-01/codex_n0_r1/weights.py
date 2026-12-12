"""Hand-specified immunophenotype scores for the Levine 32-marker panel.

No observations, fitted parameters, randomness, or I/O are used by build().
Every feature is a bounded, piecewise-linear marker membership, represented
exactly by two ReLU units. Scores reward defining markers and penalize
incompatible lineages. All cutoffs are in asinh(signal / 5) units.
"""

import numpy as np


def build(features, classes):
    marker = {name: index for index, name in enumerate(features)}
    population = {name: index for index, name in enumerate(classes)}
    n_features = len(features)
    n_classes = len(classes)
    hidden_rows = []
    hidden_biases = []
    memberships = {}

    def ramp(name, coefficients, low, high):
        """clip((sum(coefficients * x) - low) / (high - low), 0, 1)."""
        row = np.zeros(n_features, dtype=np.float64)
        for protein, coefficient in coefficients.items():
            row[marker[protein]] = coefficient
        first = len(hidden_rows)
        hidden_rows.extend((row.copy(), row.copy()))
        hidden_biases.extend((-low, -high))
        memberships[name] = (first, 1.0 / (high - low))

    # General positivity ramps tolerate dim expression and small backgrounds.
    # Different CD123 ramps distinguish low progenitor expression from the
    # bright expression characteristic of pDCs and basophils.
    definitions = (
        ("CD34", "CD34", 0.60, 1.80),
        ("CD38_stage", "CD38", 1.40, 3.00),
        ("CD123_early", "CD123", 0.50, 1.50),
        ("CD123_bright", "CD123", 1.40, 2.80),
        ("CD19", "CD19", 0.60, 2.00),
        ("CD20", "CD20", 1.40, 3.00),
        ("CD3", "CD3", 0.80, 2.40),
        ("CD4", "CD4", 0.80, 2.40),
        ("CD8", "CD8", 0.80, 2.40),
        ("CD7", "CD7", 0.80, 2.40),
        ("CD16", "CD16", 0.70, 2.10),
        ("HLA-DR", "HLA-DR", 0.80, 2.40),
        ("CD14", "CD14", 0.70, 2.20),
        ("CD64", "CD64", 0.70, 2.00),
        ("CD11b", "CD11b", 0.80, 2.40),
        ("CD11c", "CD11c", 0.80, 2.40),
        ("CD33", "CD33", 0.70, 2.20),
        ("CD13", "CD13", 0.70, 2.20),
        ("CD45RA", "CD45RA", 0.80, 2.40),
        ("CD133", "CD133", 0.60, 1.80),
        ("CD117", "CD117", 0.60, 1.80),
        ("Flt3", "Flt3", 0.60, 1.80),
        ("CD38_bright", "CD38", 3.80, 5.40),
        ("CD45_bright", "CD45", 3.00, 4.50),
    )
    for name, protein, low, high in definitions:
        ramp(name, {protein: 1.0}, low, high)

    # Either CD14 or CD64 can supply strong monocyte evidence. This avoids
    # requiring both to be bright in every monocyte maturation state.
    ramp("monocyte_anchor", {"CD14": 1.0, "CD64": 1.0}, 1.00, 3.00)

    w0 = np.zeros((n_classes, n_features), dtype=np.float64)
    bias = np.zeros(n_classes, dtype=np.float64)
    w2 = np.zeros((n_classes, len(hidden_rows)), dtype=np.float64)

    def evidence(label, name, weight):
        first, scale = memberships[name]
        row = population[label]
        w2[row, first] += weight * scale
        w2[row, first + 1] -= weight * scale

    def phenotype(label, required=(), excluded=(), supporting=()):
        # Required marker: -weight * (1 - membership).
        # Excluded marker: -weight * membership.
        # Thus an ideal defining phenotype has zero mismatch cost.
        for name, weight in required:
            bias[population[label]] -= weight
            evidence(label, name, weight)
        for name, weight in excluded:
            evidence(label, name, -weight)
        for name, weight in supporting:
            evidence(label, name, weight)

    stem_exclusions = (
        ("CD3", 7.0), ("CD19", 8.0), ("CD20", 3.0),
        ("CD14", 5.0), ("CD64", 2.5), ("CD16", 2.5),
    )
    phenotype(
        "CD34+CD38lo_HSCs",
        required=(("CD34", 8.0),),
        excluded=stem_exclusions + (("CD38_stage", 4.0), ("CD45RA", 0.35)),
        supporting=(("CD133", 0.15), ("CD117", 0.10)),
    )
    phenotype(
        "CD34+CD38+CD123-_HSPCs",
        required=(("CD34", 8.0), ("CD38_stage", 4.0)),
        excluded=stem_exclusions + (("CD123_early", 2.4),),
        supporting=(("CD117", 0.10),),
    )
    phenotype(
        "CD34+CD38+CD123+_HSPCs",
        required=(("CD34", 8.0), ("CD38_stage", 4.0), ("CD123_early", 2.4)),
        excluded=stem_exclusions,
        supporting=(("CD117", 0.10), ("CD45RA", 0.15), ("Flt3", 0.10)),
    )

    b_exclusions = (
        ("CD3", 7.0), ("CD14", 5.0), ("CD64", 2.5),
        ("CD16", 2.5), ("CD38_bright", 2.5),
    )
    phenotype(
        "Pro_B_cells",
        required=(("CD19", 6.0), ("CD34", 3.8), ("CD38_stage", 0.6)),
        excluded=b_exclusions + (("CD20", 3.6),),
    )
    phenotype(
        "Pre_B_cells",
        required=(("CD19", 6.0), ("CD38_stage", 0.6)),
        excluded=b_exclusions + (("CD34", 3.8), ("CD20", 3.6)),
    )
    phenotype(
        "Mature_B_cells",
        required=(("CD19", 6.0), ("CD20", 3.6)),
        excluded=b_exclusions + (("CD34", 3.8),),
    )
    phenotype(
        "Plasma_B_cells",
        required=(("CD38_bright", 6.0),),
        excluded=(
            ("CD34", 5.0), ("CD3", 7.0), ("CD7", 2.0),
            ("CD14", 5.0), ("CD64", 2.5), ("CD16", 2.0),
            ("CD20", 3.0), ("CD123_bright", 2.0),
            ("HLA-DR", 1.25), ("CD45_bright", 0.40),
        ),
    )

    t_exclusions = (
        ("CD19", 5.0), ("CD34", 4.0), ("CD14", 5.0), ("CD64", 2.0),
    )
    phenotype(
        "CD4_T_cells",
        required=(("CD3", 7.0), ("CD4", 3.0)),
        excluded=t_exclusions + (("CD8", 1.0),),
        supporting=(("CD7", 0.25),),
    )
    phenotype(
        "CD8_T_cells",
        required=(("CD3", 7.0), ("CD8", 3.0)),
        excluded=t_exclusions + (("CD4", 1.0),),
        supporting=(("CD7", 0.25),),
    )
    nk_exclusions = (
        ("CD3", 8.0), ("CD19", 6.0), ("CD34", 5.0),
        ("CD14", 5.0), ("CD64", 2.5), ("CD123_bright", 3.0),
    )
    phenotype(
        "CD16-_NK_cells",
        required=(("CD7", 4.5),),
        excluded=nk_exclusions + (("CD16", 2.6),),
        supporting=(("CD45RA", 0.15),),
    )
    phenotype(
        "CD16+_NK_cells",
        required=(("CD7", 4.5), ("CD16", 2.6)),
        excluded=nk_exclusions,
        supporting=(("CD45RA", 0.15),),
    )

    cd123_exclusions = (
        ("CD3", 6.0), ("CD19", 5.0), ("CD34", 5.0),
        ("CD14", 5.0), ("CD64", 3.0), ("CD16", 2.0),
        ("CD11c", 1.2),
    )
    phenotype(
        "pDCs",
        required=(("CD123_bright", 4.0), ("HLA-DR", 4.0), ("CD4", 1.0)),
        excluded=cd123_exclusions + (("CD11b", 1.0),),
        supporting=(("CD45RA", 0.20),),
    )
    phenotype(
        "Basophils",
        required=(("CD123_bright", 5.0),),
        excluded=cd123_exclusions + (("HLA-DR", 4.0),),
        supporting=(("CD33", 0.25), ("CD13", 0.15)),
    )
    phenotype(
        "Monocytes",
        required=(("monocyte_anchor", 6.0),),
        excluded=(("CD3", 6.0), ("CD19", 6.0), ("CD34", 5.0)),
        supporting=(("CD33", 0.25), ("CD11b", 0.25), ("CD11c", 0.25)),
    )

    return {
        "W0": w0,
        "b": bias,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": w2,
    }
