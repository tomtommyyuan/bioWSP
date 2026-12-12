import numpy as np

# Hand-set linear model. Score = sum_i w_i * x_i + bias (all weight on the
# "wasting" logit). Rationale: in cancer cachexia, net muscle proteolysis and
# systemic catabolism raise circulating/excreted amino acids (esp. BCAAs,
# glutamine, alanine), their catabolites, muscle-derived creatine/creatinine and
# 3-methylhistidine, kynurenine-pathway products (quinolinate, inflammation),
# one-carbon/choline-derived metabolites (DMG, dimethylamine) and TCA
# intermediates. Nearly every endogenous metabolite trends upward in the wasting
# group, so the model is a weighted "catabolic load" sum: strong weights on the
# most specific markers, moderate weights on other endogenous metabolites, small
# weights on mostly diet-derived compounds.

STRONG = {
    "Quinolinate": 1.0,
    "Valine": 1.0,
    "Leucine": 1.0,
    "N,N-Dimethylglycine": 1.0,
    "Dimethylamine": 0.9,
    "Glutamine": 0.9,
    "Creatinine": 0.8,
    "3-Hydroxyisovalerate": 0.9,
    "Isoleucine": 0.8,
    "Alanine": 0.8,
    "Pyroglutamate": 0.7,
    "tau-Methylhistidine": 0.6,
    "pi-Methylhistidine": 0.5,
    "Threonine": 0.6,
    "Serine": 0.6,
    "Asparagine": 0.6,
    "Succinate": 0.6,
    "cis-Aconitate": 0.6,
    "Creatine": 0.6,
}

DIETARY = {
    "Sucrose": 0.15,
    "Tartrate": 0.1,
    "Xylose": 0.15,
    "1,6-Anhydro-beta-D-glucose": 0.15,
    "trans-Aconitate": 0.2,
    "Trigonelline": 0.2,
}

DEFAULT = 0.35  # other endogenous metabolites


def build(features, classes):
    pos = classes.index("wasting")
    W0 = np.zeros((2, len(features)))
    for i, f in enumerate(features):
        if f in STRONG:
            w = STRONG[f]
        elif f in DIETARY:
            w = DIETARY[f]
        else:
            w = DEFAULT
        W0[pos, i] = w
    b = np.zeros(2)
    b[pos] = 1.0  # majority of patients are wasting; centre threshold below mean
    return {"W0": W0, "b": b}
