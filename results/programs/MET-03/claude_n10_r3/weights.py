import numpy as np

# Hand-set linear model: score = sum_j w_j * x_j (x = standardized log2 concentration).
# Positive weight: metabolite rises in capillary blood one minute after exhaustive exercise.
PRIOR = {
    # Glycolytic end product, the dominant marker of exhaustion (several-fold rise)
    "Lactic_acid": 2.5,
    # Glycolysis / transamination products that rise with lactate
    "Pyruvic_acid": 1.0,
    "Alanine": 1.0,
    # TCA-cycle intermediates spilling over from working muscle
    "Malic_acid": 1.0,
    "Succinic_acid": 1.0,
    "Fumaric_acid": 1.0,
    # Acetyl-group buffering by carnitine: acetylcarnitine up, free carnitine down
    "CAR_2:0": 1.0,
    "Carnitine": -1.0,
    # Purine nucleotide breakdown (ATP -> AMP -> IMP -> inosine -> hypoxanthine)
    "Hypoxanthine": 1.0,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    for name, v in PRIOR.items():
        w[idx[name]] = v
    pos = classes.index("after_exercise")
    neg = classes.index("before_exercise")
    W0 = np.zeros((len(classes), len(features)))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    return {"W0": W0, "b": np.zeros(len(classes))}
