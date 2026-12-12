"""A fixed biological heuristic; no fitting, data access, or randomness."""

import numpy as np


def build(features, classes):
    """Return two logits whose difference is the hand-written HI score."""
    idx = {name: i for i, name in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError("Feature names must be unique")
    if len(classes) != 2 or set(classes) != {
        "dosage_sensitivity_unlikely", "haploinsufficient"
    }:
        raise ValueError("Unexpected classes")

    n = len(features)

    def average(names):
        vector = np.zeros(n, dtype=np.float64)
        for name in names:
            vector[idx["log1p_tpm_" + name]] = 1.0 / len(names)
        return vector

    brain_names = sorted(
        name[len("log1p_tpm_"):]
        for name in features if name.startswith("log1p_tpm_brain_")
    )
    if len(brain_names) != 13:
        raise ValueError("Expected the 13 adult brain regions")

    # Each budget belongs to a biological compartment, not each of its samples.
    # Together these hand-chosen positive budgets sum to 2.0.
    groups = [
        (0.60, brain_names),
        (0.14, ["nerve_tibial"]),
        (0.18, ["cells_cultured_fibroblasts"]),
        (0.10, ["pituitary"]),
        (0.12, ["artery_aorta", "artery_coronary", "artery_tibial"]),
        (0.08, ["heart_atrial_appendage", "heart_left_ventricle"]),
        (0.08, ["kidney_cortex", "kidney_medulla"]),
        (0.08, ["adrenal_gland", "thyroid"]),
        (0.08, ["lung"]),
        (0.10, ["adipose_subcutaneous", "adipose_visceral_omentum",
                "breast_mammary_tissue"]),
        (0.10, ["bladder", "colon_sigmoid",
                "esophagus_gastroesophageal_junction", "esophagus_muscularis"]),
        (0.10, ["colon_transverse", "esophagus_mucosa", "minor_salivary_gland",
                "skin_not_sun_exposed_suprapubic", "skin_sun_exposed_lower_leg",
                "small_intestine_terminal_ileum", "stomach"]),
        (0.10, ["cervix_ectocervix", "cervix_endocervix", "fallopian_tube",
                "ovary", "prostate", "uterus", "vagina"]),
        (0.06, ["cells_ebv_transformed_lymphocytes", "spleen", "whole_blood"]),
        (0.04, ["liver", "pancreas"]),
        (0.03, ["muscle_skeletal"]),
        (0.01, ["testis"]),
    ]
    used = [name for _, names in groups for name in names]
    if len(used) != n or len(set(used)) != n:
        raise ValueError("Each input must belong to exactly one compartment")

    positive = np.zeros(n, dtype=np.float64)
    for budget, names in groups:
        positive += budget * average(names)

    hidden_vectors = []
    hidden_biases = []
    hidden_outputs = []

    def hinge(vector, threshold, coefficient):
        hidden_vectors.append(vector.copy())
        hidden_biases.append(-threshold)
        hidden_outputs.append(coefficient)

    # Expression is supporting evidence, not a linear measure of dosage risk.
    # f(x) = x - .85 ReLU(x - 1): retain just 15% of the slope above +1 SD.
    for i in range(n):
        unit = np.zeros(n, dtype=np.float64)
        unit[i] = 1.0
        hinge(unit, 1.0, -0.85 * positive[i])

    brain = average(brain_names)
    # A fixed somatic reference excludes the specialist compartments penalized
    # below. These are contrasts of standardized values, not TPM fold changes.
    specialist_names = ["testis", "liver", "pancreas", "whole_blood",
                        "spleen", "cells_ebv_transformed_lymphocytes"]
    reference = positive.copy()
    for name in specialist_names:
        reference[idx["log1p_tpm_" + name]] = 0.0
    reference /= reference.sum()

    nonneural = reference.copy()
    for name in brain_names + ["nerve_tibial", "pituitary"]:
        nonneural[idx["log1p_tpm_" + name]] = 0.0
    nonneural /= nonneural.sum()

    def bounded_contrast(vector, coefficient):
        # Ignore the first 0.5 standardized units; bound the active contrast
        # at 1.5 units so tissue restriction can never be a hard exclusion.
        hinge(vector, 0.5, coefficient)
        hinge(vector, 2.0, -coefficient)

    # Neuronal specialization can support HI even without broad adult expression.
    bounded_contrast(brain - nonneural, 0.35)
    # Weak priors for specialized, potentially more dispensable functions.
    # Immune restriction has the smallest penalty: many immune genes are HI.
    bounded_contrast(average(["testis"]) - reference, -0.30)
    bounded_contrast(average(["liver"]) - reference, -0.20)
    bounded_contrast(average(["pancreas"]) - reference, -0.15)
    bounded_contrast(average(["whole_blood", "spleen",
                              "cells_ebv_transformed_lymphocytes"])
                     - reference, -0.12)

    # The disclosed class prevalence sets only the offset, never the ranking.
    # This is a prior-based offset, not a claim of probability calibration.
    offset = np.log(278.0 / 21.0)
    output = np.asarray(hidden_outputs, dtype=np.float64)
    W0 = np.zeros((2, n), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W2 = np.zeros((2, len(output)), dtype=np.float64)
    for name, sign in (("haploinsufficient", 1.0),
                       ("dosage_sensitivity_unlikely", -1.0)):
        row = classes.index(name)
        W0[row] = sign * 0.5 * positive
        b[row] = sign * 0.5 * offset
        W2[row] = sign * 0.5 * output

    return {
        "W0": W0,
        "b": b,
        "W1": np.asarray(hidden_vectors, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": W2,
    }
