import numpy as np

# Hand-set weights (in units of the standardized input x) for the evidence that a
# capillary whole-blood sample was taken one minute after exhaustive cycling
# rather than at rest. Positive = higher after exhaustion. No fitting.
PRIOR = {
    # Anaerobic glycolysis end products: the dominant signal at exhaustion
    "Lactic_acid": 3.0,              # ~1 mM at rest -> ~10-15 mM at exhaustion
    "Pyruvic_acid": 1.5,
    "Alanine": 1.0,                  # pyruvate transamination, released by muscle
    "Lactoyl_Phenylalanine": 1.0,    # Lac-Phe, made from lactate (CNDP2), rises after sprints
    "Hydroxyglutaric_acid": 0.5,     # L-2HG rises with lactate/acidosis
    "2-Hydroxybutyric_acid": 0.6,
    # TCA intermediates spill from working muscle
    "Succinic_acid": 1.5,
    "Malic_acid": 1.5,
    "Fumaric_acid": 1.0,
    "alpha-Ketoglutaric_acid": 0.4,
    "Cis-Aconitic_acid": 0.3,
    "Citric_acid": 0.3,
    # Purine nucleotide breakdown (ATP -> IMP -> inosine -> hypoxanthine -> xanthine)
    "Hypoxanthine": 1.0,
    "Inosine": 0.5,
    "Xanthine": 0.4,
    # Carnitine buffering of excess acetyl-CoA
    "CAR_2:0": 0.7,
    "CAR_3:0": 0.2,
    "Carnitine": -0.5,
    # Sympathoadrenal / stress response
    "Noradrenaline": 0.6,
    "L-Norepinephrin": 0.3,
    "Cortisol": 0.2,
    "Glucose": 0.3,                  # hepatic glucose output exceeds uptake at max effort
    # Glycolytic intermediates (small, uncertain)
    "2-Phosphoglyceric_acid": 0.2,
    "3-Phosphoglyceric_acid": 0.2,
    "Dihydroxyacetone_phosphate": 0.2,
    # Branched-chain keto acids, amino acids (hemoconcentration, muscle release)
    "Ketoisovaleric_acid": 0.2,
    "3-Methyl-2-Oxovaleric_acid": 0.2,
    "Glutamine": 0.15,
    "Glutamate": -0.3,               # taken up by muscle during heavy exercise
    "Tyrosine": 0.1,
    "Phenylalanine": 0.1,
    "Creatinine": 0.1,
}

LACTATE_W = 3.0
OTHER_SCALE = 0.5
MIN_QUANT = 80  # % of training samples quantified, for the normalization reference set
CENTER_MODE = "uniform"  # "s"/"uniform": cancel a global log-shift exactly; "mean": plain mean-centering; None

# From the TASK.md table: feature, s (doublings), % quantified in training samples.
TABLE = """
1,5-Anhydroglucitol 1.90 87
2-Hydroxybutyric_acid 0.71 100
2-Phosphoglyceric_acid 1.11 100
3'-AMP 2.08 21
3-Hydroxybutyric_acid 0.60 100
4-Hydroxy-proline 0.59 100
5'-AMP 0.63 100
5'-Methylthioadenosine 0.61 100
Acetylputrescine 0.86 100
Adenine 0.93 100
Alanine 0.43 100
Aminoadipic_acid 0.95 96
Arabinose 1.03 89
Argininosuccinic_acid 1.00 94
Asparagine 0.36 100
CAR_2:0 0.66 93
CAR_4:0 0.61 100
CAR_4:0;O 0.43 65
CAR_4:1;O2 0.50 72
CAR_5:0 0.63 100
CAR_5:0;O 0.70 100
CAR_6:0 0.21 11
Cadaverine 0.80 96
Carnitine 0.37 100
Citric_acid 0.45 100
Creatine 0.46 100
Creatinine 1.09 100
Cysteic_acid 1.47 98
Cytidine 1.27 73
Cytosine 0.74 70
Dopamine 1.86 86
GABA 0.35 100
GHS,_Glutathione_reduced 1.33 39
GSSG,_Glutathione_oxidized 0.97 82
Glucono-1,5-Lactone 0.71 99
Glucose 0.91 100
Glutamate 0.30 100
Glutamine 0.30 100
Glycerophosphocholine 0.58 100
Glycine 0.46 100
Guanidineacetic_acid 0.54 100
Guanine 0.60 100
Histidine 0.44 100
Homoserine 0.53 100
Hydroxydopamine 0.99 100
Hypoxanthine 0.91 100
Inosine 1.14 93
Inositol 0.63 100
Isoleucine 0.39 100
Ketamine 0.24 41
Kynurenine 0.56 100
Lactic_acid 2.33 87
Lactose 0.84 97
Leucine 0.42 100
Mannitol 0.82 100
Mannitol-1-phosphate 1.49 85
Mevalonic_acid 1.02 100
N-Acetylserine 0.30 100
N-Methylhydantoin 0.43 100
N4-Acetylcytidine 1.37 89
NAD+ 0.43 100
NADP+ 0.67 90
Nicotinamide 0.74 100
Nicotine 0.85 100
Nicotinic_acid_adenine_dinucleotide 0.75 97
Ophthalmic_acid 0.53 100
Ornithine 0.50 100
Oxalic_acid 1.81 90
Pantothenic_acid 0.54 100
Phenylalanine 0.35 100
Phosphocholine 0.44 100
Phosphocreatine 0.43 100
Proline 0.49 100
Pseudouridine 0.65 100
Pyruvic_acid 1.49 100
Rhamnose 0.67 90
S-Adenosylmethionine 1.09 94
Spermidine 1.06 100
Spermine 2.78 100
Thiamine 0.48 11
Threonine 0.40 100
UMP 1.06 100
Uracil 0.91 61
Urea 0.69 100
Ureidosuccinic_acid 0.66 79
Uridine 0.44 100
Xanthine 1.04 100
pyridoxine 0.33 26
2,3-Dihydroxyisovaleric_acid 1.23 42
3-_carboxy-4-methyl-5-propyl-2-furanpropanoic_acid 2.28 88
3-Methyl-2-Oxovaleric_acid 0.55 100
3-Phosphoglyceric_acid 1.59 100
5-Methyluridine 0.51 44
6-Phosphogluconic_acid 0.63 100
ADP 0.43 100
ATP 0.54 73
Acetoacetic_acid 0.82 100
Adenosine 1.34 46
Allantoin 0.63 98
Arginine 0.75 100
Ascorbic_acid 1.02 99
Aspartic_acid 0.59 100
Betaine 0.70 98
Biotin 1.34 12
CAR_10:0 0.37 22
CAR_10:1 0.32 12
CAR_14:0 0.20 7
CAR_14:2;O 1.12 89
CAR_14:2;O2 1.20 55
CAR_16:0 0.70 99
CAR_16:2;O 0.57 41
CAR_18:0 0.53 83
CAR_18:1 0.73 100
CAR_18:2 0.60 89
CAR_18:2;O2 1.16 91
CAR_22:6 0.15 22
CAR_3:0 1.21 86
CAR_8:0 0.13 5
CAR_8:1 0.52 5
Caffeine 2.03 88
Choline 0.59 100
Cis-Aconitic_acid 0.64 100
Citrulline 0.66 100
Cortisol 0.52 86
Cotinine 2.28 11
Dihydroxyacetone_phosphate 0.92 71
Fructose-1,6-bisphosphate 1.16 100
Fructose-6-phosphate 0.63 100
Fumaric_acid 0.82 100
GDP 1.25 64
Gluconate 0.34 100
Glyoxylic_acid 1.10 100
Hippuric_acid 2.01 54
Hydroxyglutaric_acid 1.17 96
Indolelactic_acid 0.84 100
Ketoisovaleric_acid 0.45 100
L-Norepinephrin 0.85 40
Lactoyl_Phenylalanine 1.38 96
Lysine 0.38 100
Maleic_acid 0.59 100
Malic_acid 1.37 75
Methionine 0.62 97
N-Acetyl-L-aspartic_acid 1.44 86
N6,N6,N6-Trimethyl-L-lysine 1.18 100
Nicotinic_acid 1.50 59
Noradrenaline 1.26 99
Oxaloacetic_acid 1.42 65
Putrescine 1.04 84
Quinolinic_acid 1.12 41
Ribose 1.25 100
Ribose-5-phosphate 0.85 53
Serine 0.65 100
Serotonin 1.19 73
Succinic_acid 0.75 100
Testosterone 0.43 16
Theobromin 1.99 92
Trimethylamine_N-oxide 1.56 90
Tryptophan 0.38 100
Tyrosine 0.51 100
UDP 0.51 100
Valerolactam 0.73 80
Valine 0.38 100
Xylose 0.95 100
alpha-Ketoglutaric_acid 0.88 100
dGTP 1.91 72
"""


def _table():
    out = {}
    for line in TABLE.strip().splitlines():
        name, s, q = line.rsplit(" ", 2)
        out[name] = (float(s), float(q))
    return out


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    tab = _table()
    n = len(features)
    w = np.zeros(n)
    for name, v in PRIOR.items():
        w[idx[name]] = LACTATE_W if name == "Lactic_acid" else OTHER_SCALE * v
    s = np.array([tab[f][0] for f in features])
    q = np.array([tab[f][1] for f in features])
    ref = q >= MIN_QUANT
    if CENTER_MODE == "s":
        # A sample-wide shift of g doublings moves x_j by g / s_j. Remove it with the
        # smallest change to w, spread over well-quantified metabolites: sum_j w_j / s_j = 0.
        a = np.where(ref, 1.0 / s, 0.0)
        w = w - a * (w @ (1.0 / s)) / (a @ (1.0 / s))
    elif CENTER_MODE == "uniform":
        # same exact cancellation, but the correction spread evenly over reference features
        a = ref.astype(float)
        w = w - a * (w @ (1.0 / s)) / (a @ (1.0 / s))
    elif CENTER_MODE == "mean":
        w = w - w.mean()
    pos = classes.index("after_exercise")
    W0 = np.zeros((2, n))
    W0[pos] = w
    b = np.zeros(2)
    return {"W0": W0, "b": b}
