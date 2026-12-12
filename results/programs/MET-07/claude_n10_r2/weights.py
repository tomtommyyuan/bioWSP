import numpy as np

# Hand-set linear model for cancer-associated muscle wasting from NMR metabolite levels.
#
# Rationale:
#  * Wasting is a whole-body catabolic state: muscle proteolysis releases amino acids
#    (BCAAs, alanine, glutamine, threonine, serine...), myofibrillar breakdown releases
#    3-methylhistidine (tau-methylhistidine), creatine leaks from muscle, inflammation
#    drives the kynurenine pathway (quinolinate), and choline/one-carbon catabolites
#    (dimethylamine, N,N-dimethylglycine) and purine turnover (hypoxanthine) rise.
#  * In this kind of profile, nearly every metabolite tends to be higher in wasting
#    patients (a shared "catabolic load" axis), so every feature gets a small positive
#    baseline weight, and the mechanistically specific markers get extra weight.
#  * Purely dietary / exogenous compounds (sucrose, tartrate, xylose, trigonelline,
#    hippurate, anhydroglucose) carry little information about wasting and are
#    given near-zero weight; reduced food intake in cachexia makes them, if anything,
#    slightly lower.

BASE = 0.15

EXTRA = {
    # muscle protein breakdown: amino acids
    'Valine': 0.9,
    'Leucine': 0.8,
    'Isoleucine': 0.5,
    'Alanine': 0.6,
    'Glutamine': 0.6,
    'Threonine': 0.4,
    'Serine': 0.4,
    'Asparagine': 0.4,
    'Glycine': 0.2,
    'Histidine': 0.2,
    'Tyrosine': 0.3,
    'Lysine': 0.2,
    'Tryptophan': 0.1,
    '3-Hydroxyisovalerate': 0.5,   # leucine catabolite
    '2-Aminobutyrate': 0.2,
    '3-Aminoisobutyrate': 0.3,     # valine/thymine catabolite, muscle signal
    # myofibrillar / muscle energy markers
    'tau-Methylhistidine': 0.6,
    'pi-Methylhistidine': 0.2,
    'Creatine': 0.7,
    'Creatinine': 0.4,
    'Guanidoacetate': 0.1,
    'Methylguanidine': 0.2,
    # inflammation / kynurenine pathway
    'Quinolinate': 0.9,
    '1-Methylnicotinamide': 0.2,
    # one-carbon / choline catabolism
    'N,N-Dimethylglycine': 0.7,
    'Dimethylamine': 0.7,
    'Methylamine': 0.2,
    'Betaine': 0.1,
    # oxidative stress / glutathione cycle, purine turnover
    'Pyroglutamate': 0.6,
    'Hypoxanthine': 0.5,
    'Uracil': 0.2,
    # energy metabolism / TCA / ketones
    'Succinate': 0.5,
    'Glucose': 0.4,
    'Lactate': 0.2,
    'Acetone': 0.3,
    '3-Hydroxybutyrate': 0.3,
    'Adipate': 0.3,
    'cis-Aconitate': 0.2,
    'O-Acetylcarnitine': 0.2,
    'Carnitine': 0.1,
    'myo-Inositol': 0.2,
    'Fucose': 0.1,
    # dietary / exogenous: suppress the baseline
    'Sucrose': -0.15,
    'Tartrate': -0.15,
    'Xylose': -0.1,
    'Trigonelline': -0.15,
    'Hippurate': -0.15,
    '1,6-Anhydro-beta-D-glucose': -0.15,
    'trans-Aconitate': -0.1,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    w = np.full(len(features), BASE, dtype=float)
    for name, v in EXTRA.items():
        if name in idx:
            w[idx[name]] += v
    w = w / np.abs(w).sum() * 10.0  # scale only; ranking unaffected
    pos = classes.index('wasting')
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2
    W0[1 - pos] = -w / 2
    b = np.zeros(2)
    # small positive offset: ~2/3 of patients are wasting
    b[pos] = 0.75
    b[1 - pos] = -0.75
    return {'W0': W0, 'b': b}
