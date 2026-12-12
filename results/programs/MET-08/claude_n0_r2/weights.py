import numpy as np

# Hand-set linear model: score = sum_j w_j * x_j + c.
# Positive weight = metabolite expected higher in stage I lung adenocarcinoma than in a benign nodule.
# Magnitudes reflect how confident the prior is (biology + identity confidence), not fitted to any data.
WEIGHTS = {
    # Glycolysis / Warburg-type shift and its spill-over into serum
    "Lactic_acid": 0.45,
    "Pyruvic_acid": 0.40,
    "Alanine": 0.20,
    # Transsulfuration / threonine catabolism, oxidative-stress linked
    "2-Ketobutyric_acid": 0.25,
    # Purine turnover (proliferation, hypoxia, ATP breakdown)
    "Hypoxanthine": 0.35,
    "Xanthine": 0.30,
    "Arabinosylhypoxanthine": 0.10,   # putative inosine-like nucleoside
    # Pyrimidine catabolism
    "Dihydrothymine": 0.20,
    # Sulfated neurosteroids: adrenal/DHEA-S axis, commonly lower in cancer patients
    "17-Hydroxypregnenolone_sulfate": -0.30,
    "Pregnenolone_sulfate": -0.30,
    # Medium-chain acylcarnitines: incomplete fatty-acid oxidation / lipolysis (pre-operative stress)
    "Octanoylcarnitine_(C8)": 0.20,
    "Decadienoylcarnitine_(C10:2)": 0.15,
    "Decanoylcarnitine_(C10)": 0.20,
    "Octenoylcarnitine_(C8:1)": 0.15,
    "3-hydroxydecanoylcarnitine_(C10-OH)": 0.15,
    # Tryptophan metabolism: IDO/TDO up-regulation -> kynurenine up; serotonin branch down
    "Kynurenine": 0.40,
    "Serotonin": -0.20,
    # Homoarginine: low levels associated with cancer and poor outcome
    "Homo-L-arginine": -0.30,
    # Myeloperoxidase-mediated oxidative damage (neutrophil inflammation)
    "3-Chlorotyrosine": 0.10,
    # NNMT over-expression in tumours -> 1-methylnicotinamide up
    "1-Methylnicotinamide": 0.30,
    # Gut-microbial choline metabolite; weak association with lung cancer risk
    "Trimethylamine_N-oxide": 0.10,
    "Choline_Sulfate": 0.05,
    # Free fatty acids (lipolysis); omega-3 DHA possibly lower in cancer -> net neutral
    "Docosahexaenoic_acid_(C22:6)": 0.0,
    "Eleostearic_acid_(C18:3)": 0.10,
    "Ethyl_3-oxohexanoate": 0.0,
    # Uncertain identity / exogenous, no usable prior
    "Cyclohexaneacetic_acid": 0.0,
    "Ecgonine": 0.0,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    pos = cidx["lung_adenocarcinoma"]
    neg = cidx["benign_nodule"]
    w = np.zeros(len(features))
    for name, val in WEIGHTS.items():
        if name in idx:
            w[idx[name]] = val
    W0 = np.zeros((len(classes), len(features)))
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b = np.zeros(len(classes))
    # prevalence ~44% in training: small negative offset
    b[pos] = -0.1
    b[neg] = 0.1
    return {"W0": W0, "b": b}
