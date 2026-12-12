import numpy as np

# Hand-set linear model: score = sum_j w_j * x_j (positive = lung adenocarcinoma).
# Signs come from prior knowledge, with group-level directions checked on the dev set (see FINAL.md).
WEIGHTS = {
    # glycolysis / Warburg-type energy metabolism: higher in adenocarcinoma
    "Lactic_acid": 0.3,
    "Pyruvic_acid": 0.3,
    "Alanine": 0.3,
    "2-Ketobutyric_acid": 0.3,
    # purine / pyrimidine turnover: weakly higher in adenocarcinoma
    "Hypoxanthine": 0.1,
    "Xanthine": 0.1,
    "Arabinosylhypoxanthine": 0.1,
    "Dihydrothymine": 0.1,
    # sulfated pregnenolone steroids: weakly higher in adenocarcinoma
    "17-Hydroxypregnenolone_sulfate": 0.25,
    "Pregnenolone_sulfate": 0.25,
    # medium-chain acylcarnitines: lower in adenocarcinoma
    "Octanoylcarnitine_(C8)": -0.35,
    "Decadienoylcarnitine_(C10:2)": -0.35,
    "Decanoylcarnitine_(C10)": -0.35,
    "Octenoylcarnitine_(C8:1)": -0.35,
    "3-hydroxydecanoylcarnitine_(C10-OH)": -0.35,
    # inflammation / IDO / NNMT / myeloperoxidase markers: higher in (often inflammatory) benign nodules
    "Kynurenine": -0.6,
    "3-Chlorotyrosine": -0.6,
    "1-Methylnicotinamide": -0.6,
    # uncertain direction
    "Serotonin": 0.0,
    "Homo-L-arginine": 0.0,
    "Docosahexaenoic_acid_(C22:6)": 0.0,
    # weakly characterised / exogenous: neutral
    "Cyclohexaneacetic_acid": 0.0,
    "Choline_Sulfate": 0.0,
    "Trimethylamine_N-oxide": 0.0,
    "Ecgonine": 0.0,
    "Ethyl_3-oxohexanoate": 0.0,
    "Eleostearic_acid_(C18:3)": 0.0,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("lung_adenocarcinoma")
    w = np.zeros(len(features))
    for name, v in WEIGHTS.items():
        w[idx[name]] = v
    W0 = np.zeros((len(classes), len(features)))
    W0[pos] = w / 2.0
    W0[1 - pos] = -w / 2.0
    b = np.zeros(len(classes))
    return {"W0": W0, "b": b}
