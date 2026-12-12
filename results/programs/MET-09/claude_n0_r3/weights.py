import numpy as np

# Hand-set log-odds direction for each metabolite (per 1 SD of the standardized, log1p input).
# Positive = higher level suggests early gastric cancer. Magnitudes reflect confidence in the
# direction from the cancer-metabolomics literature, not any fitting.
PRIOR = {
    "Hypoxanthine": +0.6,                  # purine salvage / tumour hypoxia; repeatedly up in GC serum
    "5'-Methylthioadenosine": +0.5,        # MTA accumulates with polyamine synthesis / MTAP loss in tumours
    "12-HETE": +0.4,                       # pro-tumorigenic 12-LOX eicosanoid
    "Niacinamide": -0.4,                   # NAD+ salvage consumption by tumour lowers circulating nicotinamide
    "Sphingosine": +0.3,                   # sphingolipid remodelling in GC
    "Phenylacetylglutamine": +0.3,         # gut-microbial co-metabolite, dysbiosis / H. pylori-related
    "Monoethylhexyl phthalic acid": +0.3,  # exposure marker, higher in hospital-recruited patients
    "9,12,13-TODEA": +0.2,                 # linoleic-acid oxidation product (oxidative stress)
    "Glycyl-Phenylalanine": +0.2,          # dipeptide from increased proteolysis
    "Azelaic acid": -0.2,                  # dicarboxylic acid; tends lower in cancer sera
    "Taurine": 0.0,                        # conflicting direction in serum reports
    "Traumatic acid": 0.0,                 # dietary plant-derived; no clear prior
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("early_gastric_cancer")
    neg = 1 - pos
    w = np.zeros(len(features))
    for name, v in PRIOR.items():
        if name in idx:
            w[idx[name]] = v
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b = np.zeros(2)
    return {"W0": W0, "b": b}
