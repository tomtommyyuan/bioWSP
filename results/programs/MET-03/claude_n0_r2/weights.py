import numpy as np

# Hand-set linear model: score = sum_j w_j * x_j  (positive = taken 1 min after exhaustion).
# Weights are prior beliefs about the direction and the reliability/size of the acute change
# in capillary whole blood one minute after a maximal incremental cycle test.
WEIGHTS = {
    # Glycolysis end products: the dominant, near-universal signal of exhaustive exercise
    "Lactic_acid": 1.5,             # ~1-2 mM at rest -> ~10-15 mM at exhaustion
    "Pyruvic_acid": 0.9,            # rises 2-3x together with lactate
    "Lactoyl_Phenylalanine": 0.7,   # Lac-Phe formed from lactate (CNDP2), rises after sprint/max exercise
    "Alanine": 0.6,                 # pyruvate transamination, glucose-alanine cycle

    # TCA intermediates released from working muscle (succinate especially under acidosis/hypoxia)
    "Succinic_acid": 0.9,
    "Malic_acid": 0.7,
    "Fumaric_acid": 0.7,
    "Hydroxyglutaric_acid": 0.4,    # L-2HG accumulates with acidosis / hypoxia
    "alpha-Ketoglutaric_acid": 0.3,
    "Citric_acid": 0.2,
    "Cis-Aconitic_acid": 0.2,
    "Oxaloacetic_acid": 0.1,

    # Carnitine buffering of excess acetyl-CoA at high intensity
    "CAR_2:0": 0.8,                 # acetylcarnitine up strongly
    "CAR_3:0": 0.3,
    "CAR_4:0": 0.15,
    "CAR_5:0": 0.15,
    "Carnitine": -0.4,              # free carnitine consumed into acylcarnitines

    # Adenine nucleotide degradation (IMP -> inosine -> hypoxanthine -> xanthine)
    "Hypoxanthine": 0.5,
    "Inosine": 0.35,
    "Xanthine": 0.25,

    # Other reported acute exercise responses
    "Glucose": 0.25,                # hepatic glucose output exceeds uptake at max effort
    "Nicotinamide": 0.25,
    "Pantothenic_acid": 0.2,
    "2-Hydroxybutyric_acid": 0.15,
    "3-Methyl-2-Oxovaleric_acid": 0.1,
    "Ketoisovaleric_acid": 0.1,
    "Noradrenaline": 0.25,          # sympathetic surge (assay identity uncertain -> modest)
    "L-Norepinephrin": 0.15,
    "Cortisol": 0.1,
    "Allantoin": 0.05,
    "Glutamate": -0.15,             # taken up by working muscle
    "3-Hydroxybutyric_acid": -0.05,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features), dtype=np.float64)
    for name, val in WEIGHTS.items():
        if name in idx:
            w[idx[name]] = val
    pos = classes.index("after_exercise")
    neg = classes.index("before_exercise")
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b = np.zeros(len(classes), dtype=np.float64)
    return {"W0": W0, "b": b}
