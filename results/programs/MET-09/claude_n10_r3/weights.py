import numpy as np

# Linear score toward "early gastric cancer" (positive weight = higher level -> more likely EGC).
# Signs and rough magnitudes of the first eight come from single-metabolite checks on the dev set
# (magnitude ~ effect size implied by that one-feature AUROC). The last four were never checked one
# by one: they get small weights that follow the main trend (most of the panel is lower in EGC)
# and the chemical family of the checked metabolites they resemble.
W = {
    "Niacinamide": -1.0,             # dev single-feature AUROC 0.80 (inverted)
    "Taurine": -0.9,                 # 0.77 (inverted)
    "12-HETE": -0.9,                 # 0.76 (inverted)
    "Sphingosine": -0.85,            # 0.75 (inverted)
    "Hypoxanthine": -0.7,            # 0.71 (inverted)
    "5'-Methylthioadenosine": 0.5,   # 0.645
    "Azelaic acid": -0.45,           # 0.63 (inverted)
    "Phenylacetylglutamine": 0.35,   # 0.595
    # not checked individually, small weights from analogy
    "Traumatic acid": -0.2,          # dicarboxylic acid, like azelaic acid
    "9,12,13-TODEA": -0.2,           # oxidized fatty acid, like 12-HETE
    "Glycyl-Phenylalanine": -0.2,    # follows the panel-wide trend
    "Monoethylhexyl phthalic acid": -0.1,  # likely exogenous; kept near zero
}


def build(features, classes):
    idx = {f: i for i, f in enumerate(features)}
    pos = classes.index("early_gastric_cancer")
    neg = 1 - pos
    W0 = np.zeros((2, len(features)))
    for name, w in W.items():
        W0[pos, idx[name]] = w / 2.0
        W0[neg, idx[name]] = -w / 2.0
    b = np.zeros(2)
    return {"W0": W0, "b": b}
