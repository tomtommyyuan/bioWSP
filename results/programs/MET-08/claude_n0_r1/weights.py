import numpy as np

# Hand-set log-odds weight per standardized metabolite (positive = points to stage I
# lung adenocarcinoma, negative = points to a benign, stable nodule). Set from prior
# knowledge of tumour/host metabolism; magnitudes reflect how confident the prior is.
PRIOR = {
    # Glycolysis / Warburg-type carbon spill-over and related keto acids
    "Pyruvic_acid": 0.35,
    "Lactic_acid": 0.35,
    "Alanine": 0.10,
    "2-Ketobutyric_acid": 0.25,
    # Purine turnover / salvage (nucleotide demand, hypoxic tissue)
    "Hypoxanthine": 0.25,
    "Xanthine": 0.20,
    "Arabinosylhypoxanthine": 0.10,
    # Pyrimidine catabolism
    "Dihydrothymine": 0.15,
    # Tryptophan pathway: IDO/TDO activation in lung cancer raises kynurenine;
    # serotonin tends to fall as tryptophan is diverted
    "Kynurenine": 0.40,
    "Serotonin": -0.20,
    # NNMT is up-regulated in many carcinomas -> more 1-methylnicotinamide
    "1-Methylnicotinamide": 0.30,
    # Myeloperoxidase-driven oxidative/inflammatory marker
    "3-Chlorotyrosine": 0.15,
    # Low homoarginine: adverse marker in cancer and vascular disease
    "Homo-L-arginine": -0.25,
    # Adrenal sulfated steroids (DHEA-S family) tend to be lower in cancer patients
    "Pregnenolone_sulfate": -0.25,
    "17-Hydroxypregnenolone_sulfate": -0.25,
    # Medium-chain acylcarnitines: incomplete fatty-acid oxidation; weak, spread prior
    "Octanoylcarnitine_(C8)": 0.08,
    "Decadienoylcarnitine_(C10:2)": 0.06,
    "Decanoylcarnitine_(C10)": 0.05,   # heavy lower tail, keep small
    "Octenoylcarnitine_(C8:1)": 0.06,
    "3-hydroxydecanoylcarnitine_(C10-OH)": 0.06,
    # Diet/microbiome or uncertain-identity features: weak or no prior
    "Trimethylamine_N-oxide": 0.08,
    "Docosahexaenoic_acid_(C22:6)": -0.10,
    "Choline_Sulfate": 0.0,
    "Cyclohexaneacetic_acid": 0.0,
    "Ecgonine": 0.0,
    "Ethyl_3-oxohexanoate": 0.0,
    "Eleostearic_acid_(C18:3)": 0.0,
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    w = np.zeros(len(features), dtype=np.float64)
    for name, val in PRIOR.items():
        if name in idx:
            # clip each standardized input's leverage implicitly by keeping weights small
            w[idx[name]] = val
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    pos = cidx.get("lung_adenocarcinoma", 1)
    neg = cidx.get("benign_nodule", 0)
    W0[pos] = 0.5 * w
    W0[neg] = -0.5 * w
    # prevalence ~44% in training -> slight shift toward benign
    b[pos] = -0.12
    b[neg] = 0.12
    return {"W0": W0, "b": b}
