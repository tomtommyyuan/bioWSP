import numpy as np


# All coefficients are hand specified; no patient data are used by build().
# A positive coefficient means greater abundance supports adenocarcinoma.
COEFFICIENTS = {
    "Alanine": -0.75,
    "2-Ketobutyric_acid": 0.35,
    "Pyruvic_acid": 0.75,
    "Lactic_acid": 0.25,
    "Hypoxanthine": 0.25,
    "Xanthine": 0.20,
    "17-Hydroxypregnenolone_sulfate": -0.25,
    "Pregnenolone_sulfate": -0.25,
    "Dihydrothymine": 0.15,
    "Octanoylcarnitine_(C8)": -0.35,
    "Decadienoylcarnitine_(C10:2)": -0.20,
    "Decanoylcarnitine_(C10)": -0.15,
    "Octenoylcarnitine_(C8:1)": -0.20,
    "3-hydroxydecanoylcarnitine_(C10-OH)": -0.30,
    "Arabinosylhypoxanthine": -0.10,
    "Kynurenine": -0.50,
    "Serotonin": -0.35,
    "Homo-L-arginine": -0.25,
    "3-Chlorotyrosine": 0.05,
    "Cyclohexaneacetic_acid": 0.0,
    "Choline_Sulfate": -0.10,
    "Trimethylamine_N-oxide": -0.20,
    "1-Methylnicotinamide": 0.15,
    "Ecgonine": 0.0,
    "Docosahexaenoic_acid_(C22:6)": -0.20,
    "Ethyl_3-oxohexanoate": 0.0,
    "Eleostearic_acid_(C18:3)": -0.10,
}

CORE_FEATURES = {
    "2-Ketobutyric_acid", "Pyruvic_acid", "Lactic_acid",
    "Octanoylcarnitine_(C8)", "Decadienoylcarnitine_(C10:2)",
    "Decanoylcarnitine_(C10)", "Octenoylcarnitine_(C8:1)",
    "3-hydroxydecanoylcarnitine_(C10-OH)",
}


def build(features, classes):
    """Build a deterministic, manually specified serum-metabolite score."""
    if len(features) != 27 or set(features) != set(COEFFICIENTS):
        raise ValueError("Expected the 27 named serum metabolites")
    if len(classes) != 2 or set(classes) != {"benign_nodule", "lung_adenocarcinoma"}:
        raise ValueError("Unexpected classes")
    cancer = classes.index("lung_adenocarcinoma")
    benign = classes.index("benign_nodule")
    coefficients = np.array([COEFFICIENTS[name] for name in features], dtype=np.float64)
    coefficients *= np.array([1.0 if name in CORE_FEATURES else 0.5 for name in features])
    W0 = np.zeros((2, len(features)), dtype=np.float64)
    W0[cancer] = 0.5 * coefficients
    W0[benign] = -0.5 * coefficients
    b = np.zeros(2, dtype=np.float64)
    # The training prevalence supplies an intercept; AUROC does not depend on it.
    prior_log_odds = np.log(136.0 / 170.0)
    b[cancer] = 0.5 * prior_log_odds
    b[benign] = -0.5 * prior_log_odds
    return {"W0": W0, "b": b}
