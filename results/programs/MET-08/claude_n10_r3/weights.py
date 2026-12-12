import numpy as np

# Hand-set log-odds weights per standardized metabolite (positive = higher in
# stage I lung adenocarcinoma than in benign nodules). Directions: prior knowledge
# corrected by group-level sign probes on the dev set (see FINAL.md); magnitudes
# set by hand from how strongly each group separated the classes on its own.
WEIGHTS = {
    # lipid-like / exogenous features: strongest group, lower in adenocarcinoma
    "Ethyl_3-oxohexanoate": -0.6,
    "Eleostearic_acid_(C18:3)": -0.6,
    "Cyclohexaneacetic_acid": -0.6,
    # inflammation / tryptophan / amine group: lower in adenocarcinoma
    "Kynurenine": -0.35,
    "3-Chlorotyrosine": -0.35,
    "1-Methylnicotinamide": -0.35,
    "Trimethylamine_N-oxide": -0.35,
    # medium-chain acylcarnitines: lower in adenocarcinoma
    "Octanoylcarnitine_(C8)": -0.2,
    "Decadienoylcarnitine_(C10:2)": -0.2,
    "Decanoylcarnitine_(C10)": -0.2,
    "Octenoylcarnitine_(C8:1)": -0.2,
    "3-hydroxydecanoylcarnitine_(C10-OH)": -0.2,
    # glycolysis (Warburg overflow) and purine catabolism: higher in adenocarcinoma
    "Lactic_acid": 0.15,
    "Pyruvic_acid": 0.15,
    "Alanine": 0.15,
    "2-Ketobutyric_acid": 0.15,
    "Hypoxanthine": 0.15,
    "Xanthine": 0.15,
    # nucleoside / pyrimidine catabolite: lower in adenocarcinoma
    "Arabinosylhypoxanthine": -0.2,
    "Dihydrothymine": -0.2,
    # sulfated pregnenolone steroids: weakly higher in adenocarcinoma
    "17-Hydroxypregnenolone_sulfate": 0.15,
    "Pregnenolone_sulfate": 0.15,
    # weakly lower in adenocarcinoma
    "Serotonin": -0.1,
    "Homo-L-arginine": -0.1,
    "Docosahexaenoic_acid_(C22:6)": -0.1,
    # direction unknown: left out
    "Choline_Sulfate": 0.0,
    "Ecgonine": 0.0,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("lung_adenocarcinoma")
    neg = classes.index("benign_nodule")
    w = np.zeros(len(features))
    for name, v in WEIGHTS.items():
        w[idx[name]] = v
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b = np.zeros(2)
    return {"W0": W0, "b": b}
