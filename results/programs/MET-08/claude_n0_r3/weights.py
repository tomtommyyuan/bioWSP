import numpy as np

# Hand-set linear model. Positive weight = higher level points to stage I
# lung adenocarcinoma, negative = points to a benign nodule. Each weight is a
# prior from the biology of early lung cancer; size reflects confidence.
PRIOR = {
    # Warburg-type glycolysis / hypoxia and transamination
    "Lactic_acid": 0.50,
    "Pyruvic_acid": 0.40,
    "Alanine": 0.25,
    "2-Ketobutyric_acid": 0.30,
    # purine turnover and catabolism (proliferation, hypoxia)
    "Hypoxanthine": 0.30,
    "Xanthine": 0.25,
    "Arabinosylhypoxanthine": 0.15,   # putative inosine-like nucleoside
    # pyrimidine catabolism
    "Dihydrothymine": 0.15,
    # sulfated pregnane steroids fall with illness and stress
    "Pregnenolone_sulfate": -0.40,
    "17-Hydroxypregnenolone_sulfate": -0.35,
    # medium-chain acylcarnitines: weak, uncertain prior (lower in cancer)
    "Octanoylcarnitine_(C8)": -0.10,
    "Decadienoylcarnitine_(C10:2)": -0.10,
    "Decanoylcarnitine_(C10)": -0.08,
    "Octenoylcarnitine_(C8:1)": -0.08,
    "3-hydroxydecanoylcarnitine_(C10-OH)": -0.08,
    # tryptophan: IDO1 activity raises kynurenine; serotonin lower
    "Kynurenine": 0.45,
    "Serotonin": -0.20,
    # homoarginine low in chronic disease / cancer
    "Homo-L-arginine": -0.30,
    # myeloperoxidase / neutrophil oxidative inflammation
    "3-Chlorotyrosine": 0.25,
    # NNMT is over-expressed in lung tumours
    "1-Methylnicotinamide": 0.30,
    "Trimethylamine_N-oxide": 0.10,
    "Choline_Sulfate": 0.05,
    # omega-3 / polyunsaturated fatty acids lower in cancer
    "Docosahexaenoic_acid_(C22:6)": -0.30,
    "Eleostearic_acid_(C18:3)": -0.15,
    # no confident prior
    "Cyclohexaneacetic_acid": 0.0,
    "Ecgonine": 0.0,
    "Ethyl_3-oxohexanoate": 0.0,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    pos = cidx["lung_adenocarcinoma"]
    neg = cidx["benign_nodule"]
    w = np.zeros(len(features))
    for name, v in PRIOR.items():
        if name in idx:
            w[idx[name]] = v
    W0 = np.zeros((len(classes), len(features)))
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b = np.zeros(len(classes))
    # ~44% prevalence in training: slight negative offset at the typical level
    b[pos] = -0.1
    b[neg] = 0.1
    return {"W0": W0, "b": b}
