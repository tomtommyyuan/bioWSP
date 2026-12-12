import numpy as np

# Hand-set linear model for cancer-associated muscle wasting from a 63-metabolite NMR panel.
# Rationale (prior knowledge, no fitting):
#  - Wasting = net skeletal-muscle proteolysis -> release of free amino acids and their
#    catabolites: branched-chain amino acids (valine, leucine, isoleucine) and the leucine
#    catabolite 3-hydroxyisovalerate, myofibrillar 3-methylhistidine (tau-/pi-), alanine and
#    glutamine (muscle nitrogen carriers), threonine/serine/glycine/tyrosine/lysine.
#  - Creatine leaks from atrophying muscle (creatine rises), while creatinine reflects
#    muscle mass (relatively low weight).
#  - Inflammation / IDO-kynurenine activation -> quinolinate up, tryptophan consumed.
#  - Insulin resistance / gluconeogenesis -> glucose, myo-inositol up; altered
#    TCA / fatty-acid oxidation -> succinate, cis-aconitate, citrate, adipate, 2-oxoglutarate.
#  - Choline/one-carbon catabolism -> N,N-dimethylglycine, dimethylamine, betaine.
#  - Concentrations in such panels co-vary with overall analyte load, and nearly all are
#    reported higher in wasting patients, so every metabolite gets a small positive base weight.
#  - Diet/gut-microbial markers (hippurate, sucrose, tartrate, trigonelline, xylose,
#    1,6-anhydroglucose) get only the base weight minus a little (reduced intake in wasting).

BASE = 0.08

SPECIFIC = {
    # protein / muscle breakdown
    'Valine': 0.9,
    'Leucine': 0.9,
    'Isoleucine': 0.6,
    '3-Hydroxyisovalerate': 0.7,
    'tau-Methylhistidine': 0.6,
    'pi-Methylhistidine': 0.4,
    'Creatine': 0.8,
    'Alanine': 0.5,
    'Glutamine': 0.5,
    'Threonine': 0.4,
    'Serine': 0.3,
    'Glycine': 0.2,
    'Tyrosine': 0.4,
    'Lysine': 0.3,
    'Histidine': 0.3,
    'Asparagine': 0.3,
    '2-Aminobutyrate': 0.2,
    '3-Aminoisobutyrate': 0.3,
    'Pyroglutamate': 0.4,
    'Taurine': 0.3,
    'Methylguanidine': 0.2,
    'Guanidoacetate': 0.2,
    'Creatinine': 0.1,
    # inflammation / kynurenine
    'Quinolinate': 0.9,
    'Tryptophan': 0.2,
    '1-Methylnicotinamide': 0.2,
    # glucose / energy metabolism
    'Glucose': 0.7,
    'myo-Inositol': 0.5,
    'Succinate': 0.5,
    'cis-Aconitate': 0.4,
    'Citrate': 0.2,
    '2-Oxoglutarate': 0.2,
    'Adipate': 0.6,
    'Lactate': 0.2,
    'Pyruvate': 0.1,
    '3-Hydroxybutyrate': 0.2,
    'Acetone': 0.2,
    'O-Acetylcarnitine': 0.2,
    'Carnitine': 0.2,
    # one-carbon / choline
    'N,N-Dimethylglycine': 0.7,
    'Dimethylamine': 0.5,
    'Betaine': 0.2,
    'Trimethylamine N-oxide': 0.1,
    'Uracil': 0.2,
    'Hypoxanthine': 0.1,
    # dietary / microbial: reduced intake
    'Hippurate': -0.1,
    'Sucrose': -0.15,
    'Tartrate': -0.15,
    'Trigonelline': -0.1,
    'Xylose': -0.05,
    '1,6-Anhydro-beta-D-glucose': -0.1,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    w = np.full(len(features), BASE, dtype=float)
    for name, v in SPECIFIC.items():
        if name in idx:
            w[idx[name]] = BASE + v
    # scale so the score has moderate magnitude
    w = w / np.linalg.norm(w) * 1.5
    pos = classes.index('wasting')
    neg = classes.index('not_wasting')
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    b = np.zeros(2)
    # prior: ~2/3 of patients are wasting
    b[pos] = 0.35
    b[neg] = -0.35
    return {'W0': W0, 'b': b}
