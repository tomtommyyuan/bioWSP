import numpy as np

# Hand-set linear model for cancer-associated muscle wasting from an NMR metabolite panel.
# Rationale: cachexia is a whole-body catabolic state. Myofibrillar proteolysis releases
# amino acids (BCAAs, alanine, glutamine, glycine, ...) and their catabolites
# (3-hydroxyisovalerate from leucine, 2-aminobutyrate, 3-aminoisobutyrate), muscle-specific
# markers (creatine, methylhistidines), and inflammation drives tryptophan -> kynurenine ->
# quinolinate. Ketones and TCA intermediates reflect fasting/energy wasting. In this kind of
# panel nearly every metabolite tends to be higher in wasting patients (global catabolic
# load), so every feature gets a small positive base weight, plus extra weight on the
# mechanistically strongest markers. Diet/xenobiotic-derived compounds get only the base.

BASE = 0.10

EXTRA = {
    # strongest: inflammation / BCAA / muscle-breakdown markers
    'Quinolinate': 0.55,
    'Valine': 0.45,
    'Leucine': 0.45,
    'Isoleucine': 0.30,
    'N,N-Dimethylglycine': 0.40,
    '3-Hydroxyisovalerate': 0.40,
    'Creatine': 0.40,
    'tau-Methylhistidine': 0.30,
    'pi-Methylhistidine': 0.20,
    # amino acids released by proteolysis
    'Glutamine': 0.35,
    'Alanine': 0.35,
    'Pyroglutamate': 0.30,
    'Serine': 0.20,
    'Threonine': 0.25,
    'Tyrosine': 0.25,
    'Asparagine': 0.20,
    'Glycine': 0.20,
    'Histidine': 0.15,
    'Lysine': 0.15,
    '2-Aminobutyrate': 0.15,
    '3-Aminoisobutyrate': 0.15,
    'Taurine': 0.15,
    # amines / one-carbon / misc reported up in cachexia
    'Dimethylamine': 0.30,
    'Creatinine': 0.20,
    'Ethanolamine': 0.20,
    'Hippurate': 0.20,
    'Methylguanidine': 0.10,
    'Guanidoacetate': 0.10,
    # energy metabolism: glucose, ketones, TCA intermediates
    'Glucose': 0.25,
    'Succinate': 0.20,
    'Adipate': 0.20,
    '3-Hydroxybutyrate': 0.20,
    'Acetone': 0.20,
    'cis-Aconitate': 0.15,
    'Citrate': 0.10,
    'Lactate': 0.10,
    'O-Acetylcarnitine': 0.10,
    'Carnitine': 0.05,
    'myo-Inositol': 0.10,
}

# diet / microbiome / xenobiotic compounds: weak information, reduce base
DOWN = {
    'Sucrose': 0.05, 'Tartrate': 0.05, 'Xylose': 0.05, 'Trigonelline': 0.05,
    'Trimethylamine N-oxide': 0.05, '1,6-Anhydro-beta-D-glucose': 0.05,
    'trans-Aconitate': 0.05,
}


def build(features, classes):
    w = np.full(len(features), BASE, dtype=float)
    for i, f in enumerate(features):
        if f in DOWN:
            w[i] = DOWN[f]
        w[i] += EXTRA.get(f, 0.0)
    pos = classes.index('wasting')
    W0 = np.zeros((2, len(features)))
    W0[pos] = w
    b = np.zeros(2)
    # prior ~2/3 positive: shift threshold so most patients near the median score positive
    b[pos] = 0.4 * np.sqrt((w ** 2).sum())
    return {'W0': W0, 'b': b}
