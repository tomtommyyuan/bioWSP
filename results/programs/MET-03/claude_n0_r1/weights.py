import numpy as np

# Hand-set weights: expected shift of each standardized metabolite (x units) in capillary
# whole blood one minute after an exhaustive incremental cycling test vs. rest.
# Positive = higher after exercise. Magnitudes ~ (expected log2 fold change / s_j), shrunk by
# confidence. No data was used.
WEIGHTS = {
    # Anaerobic glycolysis / redox (NADH-driven LDH products)
    "Lactic_acid": 1.2,             # ~3-6x rise at exhaustion, the classic marker
    "Pyruvic_acid": 0.6,            # rises with glycolytic flux
    "Alanine": 0.6,                 # pyruvate transamination, ~+20-40%
    "2-Hydroxybutyric_acid": 0.5,   # LDH reduction of 2-ketobutyrate, known exercise marker
    "Hydroxyglutaric_acid": 0.3,    # LDH/MDH promiscuous reduction of a-KG under high NADH
    "Indolelactic_acid": 0.15,      # LDH reduction of indolepyruvate
    "Lactoyl_Phenylalanine": 0.5,   # Lac-Phe, formed from lactate, rises after sprint/exhaustion
    "Glucose": 0.2,                 # catecholamine-driven hepatic output at max effort
    "2-Phosphoglyceric_acid": 0.1,
    "3-Phosphoglyceric_acid": 0.1,
    "Dihydroxyacetone_phosphate": 0.1,
    # TCA intermediates spill into blood after intense exercise
    "Succinic_acid": 0.8,
    "Malic_acid": 0.7,
    "Fumaric_acid": 0.6,
    "alpha-Ketoglutaric_acid": 0.3,
    "Citric_acid": 0.2,
    "Cis-Aconitic_acid": 0.15,
    # Carnitine buffering of excess acetyl-CoA / short-chain acyl groups
    "CAR_2:0": 0.6,
    "CAR_3:0": 0.4,
    "CAR_4:0": 0.15,
    "CAR_5:0": 0.15,
    "Carnitine": -0.25,             # free carnitine consumed into acylcarnitines
    "CAR_16:0": 0.05,
    "CAR_18:1": 0.05,
    # Purine nucleotide breakdown (ATP -> IMP -> inosine -> hypoxanthine -> xanthine)
    "Hypoxanthine": 0.5,
    "Inosine": 0.3,
    "Xanthine": 0.3,
    "Allantoin": 0.1,
    # BCAA transamination
    "Ketoisovaleric_acid": 0.15,
    "3-Methyl-2-Oxovaleric_acid": 0.15,
    # Amino acid handling
    "Glutamine": 0.1,
    "Glutamate": -0.15,             # taken up by working muscle
    # Stress hormones
    "Noradrenaline": 0.15,
    "L-Norepinephrin": 0.15,
    "Cortisol": 0.15,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    for name, val in WEIGHTS.items():
        if name in idx:
            w[idx[name]] = val
    pos = classes.index("after_exercise")
    neg = 1 - pos
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    b = np.zeros(2)
    return {"W0": W0, "b": b}
