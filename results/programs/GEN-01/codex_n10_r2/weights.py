"""Hand-set expression evidence for gene haploinsufficiency; never fitted."""

import numpy as np


def build(features, classes):
    """Return two logits in the supplied class order."""
    idx = {name: i for i, name in enumerate(features)}
    n = len(features)

    def average(names):
        result = np.zeros(n, dtype=float)
        for name in names:
            result[idx[name]] = 1.0 / len(names)
        return result

    def tissues(*names):
        return average(["log1p_tpm_" + name for name in names])

    # Each organ system gets one vote, despite repeated atlas samples.
    brain = average([name for name in features if name.startswith("log1p_tpm_brain_")])
    groups = [
        tissues("adipose_subcutaneous", "adipose_visceral_omentum"),
        tissues("adrenal_gland"),
        tissues("artery_aorta", "artery_coronary", "artery_tibial"),
        tissues("bladder"),
        brain,
        tissues("breast_mammary_tissue"),
        tissues("cells_cultured_fibroblasts"),
        tissues("cells_ebv_transformed_lymphocytes"),
        tissues("cervix_ectocervix", "cervix_endocervix", "uterus", "vagina"),
        tissues("colon_sigmoid", "colon_transverse", "small_intestine_terminal_ileum", "stomach"),
        tissues("esophagus_gastroesophageal_junction", "esophagus_mucosa", "esophagus_muscularis"),
        tissues("fallopian_tube", "ovary"),
        tissues("heart_atrial_appendage", "heart_left_ventricle"),
        tissues("kidney_cortex", "kidney_medulla"),
        tissues("liver"),
        tissues("lung"),
        tissues("minor_salivary_gland"),
        tissues("muscle_skeletal"),
        tissues("nerve_tibial"),
        tissues("pancreas"),
        tissues("pituitary"),
        tissues("prostate"),
        tissues("skin_not_sun_exposed_suprapubic", "skin_sun_exposed_lower_leg"),
        tissues("spleen"),
        tissues("testis"),
        tissues("thyroid"),
        tissues("whole_blood"),
    ]
    broad = np.mean(groups, axis=0)

    # Broadly used cellular machinery and neural dosage-sensitive regulators
    # provide two complementary, deliberately simple expression priors.
    score_weights = 1.0 * broad + 1.0 * brain
    score_bias = np.log(278.0 / 21.0)
    positive = classes.index("haploinsufficient")
    negative = classes.index("dosage_sensitivity_unlikely")
    W0 = np.zeros((len(classes), n), dtype=float)
    b = np.zeros(len(classes), dtype=float)
    W0[positive] = 0.5 * score_weights
    W0[negative] = -0.5 * score_weights
    b[positive] = 0.5 * score_bias
    b[negative] = -0.5 * score_bias
    return {"W0": W0, "b": b}
