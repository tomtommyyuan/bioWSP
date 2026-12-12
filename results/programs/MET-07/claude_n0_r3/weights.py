import numpy as np

# Hand-set linear model. Score = weighted mean of standardized log-concentrations.
# Rationale: in cancer cachexia, accelerated muscle proteolysis and catabolism raise
# circulating/excreted amino acids (esp. BCAAs, alanine, glutamine), muscle-energy
# metabolites (creatine), myofibrillar breakdown markers (methylhistidines),
# tryptophan-kynurenine pathway products (quinolinate, inflammation), and one-carbon /
# choline catabolites (N,N-dimethylglycine, dimethylamine). Diet-derived compounds
# (sucrose, tartrate, xylose, hippurate, trigonelline, TMAO, anhydroglucose) carry
# little disease signal and get low weight.

STRONG = 1.0
MED = 0.65
DEFAULT = 0.45
LOW = 0.15

WEIGHTS = {
    # strongest expected signals
    'Quinolinate': STRONG,
    'Valine': STRONG,
    'Leucine': STRONG,
    'Isoleucine': 0.85,
    'N,N-Dimethylglycine': STRONG,
    'Glutamine': STRONG,
    'Creatine': STRONG,
    '3-Hydroxyisovalerate': STRONG,  # leucine catabolite
    'Dimethylamine': 0.85,
    'Alanine': 0.9,
    'tau-Methylhistidine': 0.8,     # myofibrillar breakdown
    'pi-Methylhistidine': 0.6,
    # moderate: amino acids & catabolic intermediates
    'Succinate': MED,
    'Pyroglutamate': MED,
    'Tryptophan': MED,
    'Adipate': MED,
    'Serine': MED,
    'Threonine': MED,
    'Glycine': MED,
    'Histidine': MED,
    'Tyrosine': MED,
    'Lysine': MED,
    'Asparagine': MED,
    '3-Aminoisobutyrate': MED,
    '2-Aminobutyrate': MED,
    'Creatinine': 0.5,
    'cis-Aconitate': MED,
    'Citrate': 0.55,
    '2-Oxoglutarate': 0.55,
    'Betaine': 0.55,
    'Carnitine': 0.55,
    'O-Acetylcarnitine': MED,
    'Acetone': 0.55,
    '3-Hydroxybutyrate': 0.55,
    'Methylguanidine': 0.55,
    'Taurine': 0.55,
    'Ethanolamine': 0.55,
    'Guanidoacetate': 0.5,
    'myo-Inositol': 0.5,
    '1-Methylnicotinamide': 0.55,
    'Uracil': 0.5,
    'Hypoxanthine': 0.5,
    'Pantothenate': 0.5,
    'Fumarate': 0.5,
    'Fucose': 0.5,
    'Lactate': 0.45,
    'Pyruvate': 0.4,
    # diet / microbiome derived: weak
    'Sucrose': LOW,
    'Tartrate': LOW,
    'Xylose': LOW,
    'Hippurate': 0.1,
    'Trigonelline': 0.2,
    'Trimethylamine N-oxide': 0.25,
    '1,6-Anhydro-beta-D-glucose': LOW,
    'trans-Aconitate': 0.2,
    'Glucose': 0.3,
    'Formate': 0.3,
    'Acetate': 0.3,
    'Methylamine': 0.35,
    'Glycolate': 0.35,
    '3-Indoxylsulfate': 0.35,
    '4-Hydroxyphenylacetate': 0.35,
    '2-Hydroxyisobutyrate': 0.4,
}


def build(features, classes):
    w = np.array([WEIGHTS.get(f, DEFAULT) for f in features], dtype=float)
    w = w / w.sum()  # score ~ weighted average z-score
    pos = classes.index('wasting')
    neg = classes.index('not_wasting')
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    b = np.zeros(2)
    # ~2/3 of patients are wasting: shift threshold so roughly that share scores > 0
    bias = 0.15
    b[pos] = bias / 2
    b[neg] = -bias / 2
    return {'W0': W0, 'b': b}
