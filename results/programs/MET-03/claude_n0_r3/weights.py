import numpy as np

# Hand-set weights (in units of standardized log2 concentration) reflecting the
# known whole-blood metabolite response one minute after exhaustive incremental
# cycling: glycolytic end products, TCA intermediates, acetylcarnitine, purine
# breakdown products and catecholamines rise; free carnitine and glutamate fall.
WEIGHTS = {
    # glycolysis end products / anaerobic flux
    "Lactic_acid": 2.0,
    "Pyruvic_acid": 1.0,
    "Alanine": 0.6,
    "Hydroxyglutaric_acid": 0.5,   # L-2-HG rises with lactate / reductive stress
    "2-Hydroxybutyric_acid": 0.3,
    "Lactoyl_Phenylalanine": 0.3,  # formed from lactate
    "Glucose": 0.2,
    # TCA intermediates spill into blood at high intensity
    "Succinic_acid": 1.0,
    "Malic_acid": 1.0,
    "Fumaric_acid": 0.8,
    "alpha-Ketoglutaric_acid": 0.3,
    "Citric_acid": 0.2,
    "Cis-Aconitic_acid": 0.2,
    # acetyl-group buffering by carnitine
    "CAR_2:0": 1.0,
    "CAR_3:0": 0.2,
    "Carnitine": -0.5,
    # purine nucleotide degradation
    "Hypoxanthine": 0.7,
    "Inosine": 0.4,
    "Xanthine": 0.3,
    # sympathoadrenal / stress response
    "L-Norepinephrin": 0.5,
    "Noradrenaline": 0.5,
    "Cortisol": 0.2,
    # amino acids taken up by working muscle
    "Glutamate": -0.3,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    d = np.zeros(len(features))
    for name, w in WEIGHTS.items():
        if name in idx:
            d[idx[name]] = w
    pos = classes.index("after_exercise") if "after_exercise" in classes else 1
    neg = 1 - pos
    W0 = np.zeros((2, len(features)))
    W0[pos] = d / 2.0
    W0[neg] = -d / 2.0
    b = np.zeros(2)
    return {"W0": W0, "b": b}
