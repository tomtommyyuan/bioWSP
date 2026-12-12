import numpy as np

# Hand-set prior weights (no fitting). Positive = higher in cancer-associated muscle wasting.
# Rationale: catabolic proteolysis of skeletal muscle releases amino acids (BCAA, alanine,
# glutamine), muscle-specific markers (3-methylhistidines, creatine/creatinine flux), and
# TCA-cycle / one-carbon / kynurenine-pathway intermediates (quinolinate, cis-aconitate,
# succinate, N,N-dimethylglycine). Across this kind of profile, wasting patients show
# broadly elevated levels of most metabolites, so nearly all weights are positive, with
# the largest on the best-supported catabolic markers and the smallest on dietary ones.
STRONG = 2.0
MED = 1.0
WEAK = 0.4

WEIGHTS = {
    # strongest catabolic / cachexia markers
    "Quinolinate": STRONG,
    "Valine": STRONG,
    "Leucine": STRONG,
    "N,N-Dimethylglycine": STRONG,
    "cis-Aconitate": STRONG,
    "Dimethylamine": 1.5,
    "Glutamine": 1.5,
    "3-Hydroxyisovalerate": 1.5,
    "Creatinine": 1.5,
    "Succinate": 1.5,
    "Alanine": 1.5,
    "tau-Methylhistidine": 1.5,
    "pi-Methylhistidine": 1.2,
    "Isoleucine": 1.5,
    "Adipate": 1.2,
    "Pyroglutamate": 1.2,
    "Creatine": 1.2,
    "3-Aminoisobutyrate": 1.0,
    # amino acids and other moderate markers
    "Serine": MED, "Threonine": MED, "Tyrosine": MED, "Histidine": MED,
    "Asparagine": MED, "Glycine": MED, "Lysine": MED, "Tryptophan": 0.8,
    "Citrate": MED, "2-Oxoglutarate": MED, "myo-Inositol": MED, "Betaine": MED,
    "Carnitine": MED, "O-Acetylcarnitine": MED, "Taurine": MED,
    "Trimethylamine N-oxide": 0.8, "Methylamine": 0.8, "Formate": 0.8,
    "Ethanolamine": MED, "Uracil": 0.8, "1-Methylnicotinamide": 0.8,
    "Pantothenate": 0.8, "Trigonelline": 0.6, "2-Hydroxyisobutyrate": 0.8,
    "3-Indoxylsulfate": 0.8, "4-Hydroxyphenylacetate": 0.8, "Hypoxanthine": 0.8,
    "Guanidoacetate": 0.8, "Glycolate": 0.6, "Fumarate": 0.8, "Pyruvate": 0.8,
    "Lactate": 0.8, "Fucose": 0.8, "Hippurate": 0.6, "Methylguanidine": 0.6,
    "3-Hydroxybutyrate": 0.6, "Acetone": 0.5, "2-Aminobutyrate": 0.6,
    # mostly dietary / exogenous: weak
    "Sucrose": WEAK, "Tartrate": WEAK, "Xylose": WEAK,
    "1,6-Anhydro-beta-D-glucose": WEAK, "Glucose": 0.5, "Acetate": 0.5,
    "trans-Aconitate": WEAK,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    w = np.zeros(len(features))
    for name, v in WEIGHTS.items():
        if name in idx:
            w[idx[name]] = v
    # normalise so the score is a weighted mean of standardized inputs
    w = w / w.sum()
    pos = classes.index("wasting")
    neg = classes.index("not_wasting")
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    # inputs are centred on the training mean; 2/3 of training patients are wasting,
    # so put the threshold slightly below the mean.
    b = np.zeros(2)
    b[pos] = 0.25 / 2
    b[neg] = -0.25 / 2
    return {"W0": W0, "b": b}
