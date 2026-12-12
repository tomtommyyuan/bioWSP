"""Hand-written adult-tissue expression prior for gene haploinsufficiency.

No examples, labels, fitted parameters, or external resources are used by build.
"""

import numpy as np


def build(features, classes):
    index = {name: i for i, name in enumerate(features)}
    if len(features) != 54 or len(index) != 54:
        raise ValueError("Expected the 54 distinct expression features")
    if len(classes) != 2 or set(classes) != {
        "dosage_sensitivity_unlikely", "haploinsufficient"
    }:
        raise ValueError("Unexpected classes")

    # Magnitudes of the supplied tissue-specific first percentiles. These are
    # approximate low-expression reference points, not measured zero-TPM values.
    # A rescaled activity of 1 corresponds to standardized input zero, while 0
    # corresponds to this low reference. This is not a cross-tissue TPM ratio.
    low_reference = {
        "adipose_subcutaneous": 1.48,
        "adipose_visceral_omentum": 1.47,
        "adrenal_gland": 1.39,
        "artery_aorta": 1.45,
        "artery_coronary": 1.51,
        "artery_tibial": 1.48,
        "bladder": 1.56,
        "brain_amygdala": 1.50,
        "brain_anterior_cingulate_cortex_ba24": 1.55,
        "brain_caudate_basal_ganglia": 1.56,
        "brain_cerebellar_hemisphere": 1.57,
        "brain_cerebellum": 1.60,
        "brain_cortex": 1.60,
        "brain_frontal_cortex_ba9": 1.60,
        "brain_hippocampus": 1.50,
        "brain_hypothalamus": 1.59,
        "brain_nucleus_accumbens_basal_ganglia": 1.55,
        "brain_putamen_basal_ganglia": 1.49,
        "brain_spinal_cord_cervical_c_1": 1.48,
        "brain_substantia_nigra": 1.49,
        "breast_mammary_tissue": 1.52,
        "cells_cultured_fibroblasts": 1.37,
        "cells_ebv_transformed_lymphocytes": 1.16,
        "cervix_ectocervix": 1.62,
        "cervix_endocervix": 1.64,
        "colon_sigmoid": 1.54,
        "colon_transverse": 1.55,
        "esophagus_gastroesophageal_junction": 1.50,
        "esophagus_mucosa": 1.45,
        "esophagus_muscularis": 1.50,
        "fallopian_tube": 1.57,
        "heart_atrial_appendage": 1.39,
        "heart_left_ventricle": 1.24,
        "kidney_cortex": 1.38,
        "kidney_medulla": 1.48,
        "liver": 1.21,
        "lung": 1.56,
        "minor_salivary_gland": 1.53,
        "muscle_skeletal": 1.22,
        "nerve_tibial": 1.67,
        "ovary": 1.50,
        "pancreas": 1.28,
        "pituitary": 1.67,
        "prostate": 1.62,
        "skin_not_sun_exposed_suprapubic": 1.47,
        "skin_sun_exposed_lower_leg": 1.48,
        "small_intestine_terminal_ileum": 1.59,
        "spleen": 1.40,
        "stomach": 1.46,
        "testis": 1.75,
        "thyroid": 1.56,
        "uterus": 1.54,
        "vagina": 1.66,
        "whole_blood": 0.99,
    }
    if set(index) != {"log1p_tpm_" + name for name in low_reference}:
        raise ValueError("Unexpected tissue feature names")

    def tissue_mean(names):
        row = np.zeros(len(features), dtype=np.float64)
        for name in names:
            row[index["log1p_tpm_" + name]] += (
                1.0 / (len(names) * low_reference[name])
            )
        return row

    # Each anatomical group gets one summary, regardless of its tissue count.
    # Coefficients sum to 3.20; CNS, nerve, pituitary and fibroblasts receive
    # additional emphasis for neuronal, regulatory and connective-tissue roles.
    groups = [
        ("adipose", 0.14, ["adipose_subcutaneous", "adipose_visceral_omentum"]),
        ("adrenal", 0.12, ["adrenal_gland"]),
        ("vascular", 0.16, ["artery_aorta", "artery_coronary", "artery_tibial"]),
        ("brain", 0.70, [name for name in low_reference if name.startswith("brain_")]),
        ("fibroblasts", 0.20, ["cells_cultured_fibroblasts"]),
        ("immune", 0.10, ["cells_ebv_transformed_lymphocytes", "spleen", "whole_blood"]),
        ("pelvic", 0.12, ["bladder", "cervix_ectocervix", "cervix_endocervix", "uterus", "vagina"]),
        ("gut", 0.16, ["colon_sigmoid", "colon_transverse", "esophagus_gastroesophageal_junction", "esophagus_mucosa", "esophagus_muscularis", "small_intestine_terminal_ileum", "stomach"]),
        ("reproductive", 0.08, ["fallopian_tube", "ovary", "prostate"]),
        ("heart", 0.14, ["heart_atrial_appendage", "heart_left_ventricle"]),
        ("kidney", 0.12, ["kidney_cortex", "kidney_medulla"]),
        ("liver", 0.05, ["liver"]),
        ("lung", 0.14, ["lung"]),
        ("secretory", 0.08, ["minor_salivary_gland", "pancreas"]),
        ("muscle", 0.08, ["muscle_skeletal"]),
        ("nerve", 0.24, ["nerve_tibial"]),
        ("pituitary", 0.20, ["pituitary"]),
        ("skin", 0.10, ["skin_not_sun_exposed_suprapubic", "skin_sun_exposed_lower_leg"]),
        ("testis", 0.05, ["testis"]),
        ("thyroid", 0.12, ["thyroid"]),
        ("breast", 0.10, ["breast_mammary_tissue"]),
    ]
    group_rows = {name: tissue_mean(tissues) for name, _, tissues in groups}
    hidden_rows, hidden_biases, hidden_coefficients = [], [], []

    def capped_ramp(row, offset, width, coefficient):
        # coefficient * clip(row @ x + offset, 0, width), exactly represented
        # by two ReLU units. Saturation limits the influence of extreme inputs.
        hidden_rows.extend([row.copy(), row.copy()])
        hidden_biases.extend([offset, offset - width])
        hidden_coefficients.extend([coefficient, -coefficient])

    for name, coefficient, _ in groups:
        capped_ramp(group_rows[name], 1.0, 1.25, coefficient)

    # An organ-balanced somatic reference avoids counting 13 CNS measurements
    # as 13 independent observations, or letting testis define broad expression.
    somatic_names = [name for name, _, _ in groups if name != "testis"]
    somatic = np.mean([group_rows[name] for name in somatic_names], axis=0)
    non_neural_names = [
        name for name in somatic_names if name not in {"brain", "nerve", "pituitary"}
    ]
    non_neural = np.mean([group_rows[name] for name in non_neural_names], axis=0)

    # Allow restricted neuronal expression to help even without broad activity.
    # A smaller analogous term supports connective-tissue regulatory programs.
    capped_ramp(group_rows["brain"] - non_neural, -0.25, 1.25, 0.55)
    capped_ramp(group_rows["fibroblasts"] - somatic, -0.35, 1.00, 0.15)

    blood_dominance = (
        0.60 * tissue_mean(["whole_blood"])
        + 0.30 * tissue_mean(["spleen"])
        + 0.10 * tissue_mean(["cells_ebv_transformed_lymphocytes"])
    )
    mucosal_secretory = tissue_mean([
        "colon_transverse", "esophagus_mucosa", "small_intestine_terminal_ileum",
        "stomach", "minor_salivary_gland", "pancreas",
    ])
    # These are weak, bounded specialization priors, not exclusions. Penalties
    # depend on relative prominence and preserve evidence from other tissues.
    for row, coefficient in [
        (group_rows["testis"], -0.28),
        (group_rows["liver"], -0.30),
        (blood_dominance, -0.22),
        (group_rows["skin"], -0.15),
        (mucosal_secretory, -0.12),
    ]:
        capped_ramp(row - somatic, -0.40, 1.25, coefficient)

    # A small linear term preserves distinctions after the breadth terms cap.
    linear_score = 0.08 * somatic + 0.10 * group_rows["brain"]
    # Known class counts set only the score offset; they cannot change AUROC.
    intercept = np.log(278.0 / 21.0) - sum(c for _, c, _ in groups)
    score_coefficients = np.asarray(hidden_coefficients, dtype=np.float64)
    h = len(hidden_rows)
    if not 1 <= h <= 64:
        raise ValueError("Hidden layer exceeds the permitted size")

    W0 = np.zeros((2, len(features)), dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    W2 = np.zeros((2, h), dtype=np.float64)
    for class_name, sign in [("haploinsufficient", 0.5), ("dosage_sensitivity_unlikely", -0.5)]:
        k = classes.index(class_name)
        W0[k] = sign * linear_score
        b[k] = sign * intercept
        W2[k] = sign * score_coefficients
    return {
        "W0": W0,
        "b": b,
        "W1": np.asarray(hidden_rows, dtype=np.float64),
        "b1": np.asarray(hidden_biases, dtype=np.float64),
        "W2": W2,
    }
