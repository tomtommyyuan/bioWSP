"""Hand-set adult-expression heuristic; no learned parameters or data access."""

import numpy as np


def build(features, classes):
    """Return weights for the specified two-class residual ReLU model."""
    index = {name: i for i, name in enumerate(features)}
    class_index = {name: i for i, name in enumerate(classes)}
    if len(index) != 54 or len(features) != 54:
        raise ValueError("Expected 54 distinct tissue features.")
    if len(classes) != 2 or set(classes) != {
        "dosage_sensitivity_unlikely", "haploinsufficient"
    }:
        raise ValueError("Unexpected class names.")

    def tissue_mean(*suffixes):
        vector = np.zeros(len(features), dtype=np.float64)
        for suffix in suffixes:
            vector[index["log1p_tpm_" + suffix]] += 1.0 / len(suffixes)
        return vector

    # Each number is the TOTAL influence assigned to a tissue group.
    # Related atlas samples divide that influence instead of multiplying it.
    groups = [
        ("brain", 0.80, (
            "brain_amygdala", "brain_anterior_cingulate_cortex_ba24",
            "brain_caudate_basal_ganglia", "brain_cerebellar_hemisphere",
            "brain_cerebellum", "brain_cortex", "brain_frontal_cortex_ba9",
            "brain_hippocampus", "brain_hypothalamus",
            "brain_nucleus_accumbens_basal_ganglia",
            "brain_putamen_basal_ganglia", "brain_spinal_cord_cervical_c_1",
            "brain_substantia_nigra",
        )),
        ("nerve", 0.12, ("nerve_tibial",)),
        ("fibroblasts", 0.10, ("cells_cultured_fibroblasts",)),
        ("lymphoblasts", 0.04, ("cells_ebv_transformed_lymphocytes",)),
        ("pituitary", 0.07, ("pituitary",)),
        ("endocrine", 0.10, ("adrenal_gland", "thyroid")),
        ("arteries", 0.10, ("artery_aorta", "artery_coronary", "artery_tibial")),
        ("heart", 0.10, ("heart_atrial_appendage", "heart_left_ventricle")),
        ("kidney", 0.08, ("kidney_cortex", "kidney_medulla")),
        ("digestive", 0.10, (
            "colon_sigmoid", "colon_transverse",
            "esophagus_gastroesophageal_junction", "esophagus_mucosa",
            "esophagus_muscularis", "small_intestine_terminal_ileum", "stomach",
        )),
        ("adipose", 0.07, ("adipose_subcutaneous", "adipose_visceral_omentum")),
        ("skin", 0.07, ("skin_not_sun_exposed_suprapubic", "skin_sun_exposed_lower_leg")),
        ("lung", 0.08, ("lung",)),
        ("bladder", 0.04, ("bladder",)),
        ("reproductive", 0.10, (
            "breast_mammary_tissue", "cervix_ectocervix", "cervix_endocervix",
            "fallopian_tube", "ovary", "prostate", "uterus", "vagina",
        )),
        ("secretory", 0.06, ("liver", "pancreas", "minor_salivary_gland")),
        ("immune", 0.05, ("spleen", "whole_blood")),
        ("testis", 0.02, ("testis",)),
        ("muscle", 0.05, ("muscle_skeletal",)),
    ]

    means = {}
    expression_weights = np.zeros(len(features), dtype=np.float64)
    covered = []
    for name, strength, tissues in groups:
        means[name] = tissue_mean(*tissues)
        expression_weights += strength * means[name]
        covered.extend("log1p_tpm_" + tissue for tissue in tissues)
    if len(covered) != len(features) or set(covered) != set(features):
        raise ValueError("Tissue groups must cover every input exactly once.")

    positive = class_index["haploinsufficient"]
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    W0[positive] = expression_weights
    b = np.zeros(len(classes), dtype=np.float64)
    # The stated class odds provide an offset, not a fitted calibration.
    # This constant has no effect on AUROC.
    b[positive] = np.log(278.0 / 21.0)

    hidden_rows = []
    hidden_biases = []
    hidden_outputs = []

    def hinge(vector, threshold, coefficient):
        hidden_rows.append(vector.copy())
        hidden_biases.append(-threshold)
        hidden_outputs.append(coefficient)

    # f(z) = z - 0.8*relu(z-1): retain only 20% of the incremental
    # expression evidence above +1 SD. Broad moderate expression can thus
    # outweigh an isolated large peak, while very high values retain order.
    for i, coefficient in enumerate(expression_weights):
        unit = np.zeros(len(features), dtype=np.float64)
        unit[i] = 1.0
        hinge(unit, 1.0, -0.80 * coefficient)

    # A balanced reference built from peripheral tissue groups. Exclude the
    # groups whose selectivity is scored below, and the two cultured lines.
    reference_names = (
        "endocrine", "arteries", "heart", "kidney", "digestive", "adipose",
        "skin", "lung", "bladder", "reproductive", "muscle",
    )
    reference = sum(means[name] for name in reference_names) / len(reference_names)

    def bounded_excess(vector, threshold, width, coefficient):
        # coefficient * min(max(vector @ x - threshold, 0), width)
        hinge(vector, threshold, coefficient)
        hinge(vector, threshold + width, -coefficient)

    # Neural enrichment can support dosage sensitivity even when the gene
    # has little expression in other adult tissues. No enrichment is neutral.
    bounded_excess(means["brain"] - reference, 0.0, 1.5, 0.45)

    # Weak, capped priors for unusually restricted expression. These are
    # contrasts between standardized values, NOT TPM ratios or measurements
    # of true tissue specificity. Absolute expression in these tissues is
    # still positively weighted above, including immune and endocrine genes.
    bounded_excess(means["testis"] - reference, 1.0, 2.0, -0.35)
    immune = tissue_mean("spleen", "whole_blood", "cells_ebv_transformed_lymphocytes")
    bounded_excess(immune - reference, 1.25, 2.0, -0.25)
    bounded_excess(means["secretory"] - reference, 1.25, 2.0, -0.20)

    W1 = np.stack(hidden_rows)
    b1 = np.asarray(hidden_biases, dtype=np.float64)
    W2 = np.zeros((len(classes), len(hidden_rows)), dtype=np.float64)
    W2[positive] = np.asarray(hidden_outputs, dtype=np.float64)
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
