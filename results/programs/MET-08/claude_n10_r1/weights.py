import numpy as np

# Linear model: score = sum_j w_j * x_j. Positive w_j = metabolite higher in stage I lung
# adenocarcinoma than in a benign nodule. Directions per metabolite group come from biological
# priors; group directions were checked one group at a time on the dev set (see FINAL.md), and
# group strengths are hand-set from those single-group results. Within a group, relative weights
# follow the prior confidence of each metabolite.

# (group scale, {feature: within-group signed prior weight})
GROUPS = [
    # free fatty acids: lower in adenocarcinoma (strongest group)
    (0.6, {"Docosahexaenoic_acid_(C22:6)": -1.0,
           "Ethyl_3-oxohexanoate": -1.0,
           "Eleostearic_acid_(C18:3)": -1.0}),
    # medium-chain acylcarnitines: lower in adenocarcinoma
    (0.3, {"Octanoylcarnitine_(C8)": -1.0,
           "Decadienoylcarnitine_(C10:2)": -1.0,
           "Decanoylcarnitine_(C10)": -1.0,
           "Octenoylcarnitine_(C8:1)": -1.0,
           "3-hydroxydecanoylcarnitine_(C10-OH)": -1.0}),
    # exogenous / diet-derived compounds: lower in adenocarcinoma
    (0.4, {"Cyclohexaneacetic_acid": -1.0,
           "Choline_Sulfate": -1.0,
           "Ecgonine": -1.0}),
    # glycolytic overflow (Warburg): higher in adenocarcinoma
    (0.3, {"Alanine": 0.4,
           "2-Ketobutyric_acid": 0.5,
           "Pyruvic_acid": 0.7,
           "Lactic_acid": 0.7}),
    # purine catabolism: weakly higher in adenocarcinoma
    (0.2, {"Hypoxanthine": 0.6,
           "Xanthine": 0.5,
           "Arabinosylhypoxanthine": 0.3}),
    # sulfated pregnenolones: higher in adenocarcinoma
    (0.2, {"17-Hydroxypregnenolone_sulfate": 1.0,
           "Pregnenolone_sulfate": 1.0}),
    # amino-acid derivatives and amines: as a block, opposite to my initial priors
    (0.3, {"Kynurenine": -0.6,
           "Serotonin": 0.4,
           "Homo-L-arginine": 0.5,
           "3-Chlorotyrosine": -0.4,
           "Trimethylamine_N-oxide": -0.3,
           "1-Methylnicotinamide": -0.5,
           "Dihydrothymine": -0.3}),
]


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("lung_adenocarcinoma")
    neg = classes.index("benign_nodule")
    w = np.zeros(len(features))
    for scale, members in GROUPS:
        for f, v in members.items():
            w[idx[f]] = scale * v
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2
    W0[neg] = -w / 2
    b = np.zeros(2)
    return {"W0": W0, "b": b}
