import numpy as np

# Hand-set model: colorectal cancers bleed and shed cells into the lumen, so stool from CRC
# patients carries more intact blood- and membrane-derived lipids (lipoprotein cholesteryl
# esters, phosphatidylcholines, sphingomyelins, plasmalogens, ceramides). Dietary/bacterial
# glycerolipids (TG, DG, MG) are treated as uninformative noise.
#
# Score = sum_g w_g * clip(mean_g(x), upper=CAP), where mean_g is the mean of the
# standardized inputs in lipid group g. The cap is implemented with one ReLU unit per group:
# min(m, CAP) = m - relu(m - CAP).

CAP = 2.0

GROUP_WEIGHTS = {
    "CE": 1.0,          # plasma lipoprotein cholesteryl esters -> occult blood
    "PC": 1.0,          # intact diacyl PC: blood cells / plasma / shed epithelium
    "SM": 1.0,          # plasma + membrane sphingomyelins
    "ether": 0.8,       # PC/PE plasmalogens & alkyl ethers: erythrocyte/leukocyte membranes
    "PE": 0.6,          # diacyl PE: cell membranes
    "Cer": 0.6,         # ceramides: membrane turnover, tumour sphingolipid metabolism
    "GlcCer": 0.5,
    "dhSM": 0.4,        # dihydro-SM, partly bacterial/dietary
    "CholS": 0.3,       # cholesterol sulfate, colonocyte-derived
}


def group_of(name):
    n = name.strip()
    if n.startswith("CE("):
        return "CE"
    if n.startswith("Cholesterol sulfate"):
        return "CholS"
    if n.startswith("GlcCer"):
        return "GlcCer"
    if n.startswith("Cer("):
        return "Cer"
    if n.startswith("SM("):
        return "dhSM" if "d18:0" in n else "SM"
    if n.startswith("PC(O-") or n.startswith("PC(P-") or n.startswith("PE(O-") or n.startswith("PE(P-"):
        return "ether"
    if n.startswith("PC("):
        return "PC"
    if n.startswith("PE("):
        return "PE"
    return None  # TG, DG, MG: not used


def build(features, classes):
    F = len(features)
    ci = {c: i for i, c in enumerate(classes)}
    pos, neg = ci["crc"], ci["ctrl_or_aa"]

    groups = list(GROUP_WEIGHTS.keys())
    H = len(groups)
    M = np.zeros((H, F))  # group-mean projection
    for j, f in enumerate(features):
        g = group_of(f)
        if g is not None:
            M[groups.index(g), j] = 1.0
    counts = M.sum(axis=1, keepdims=True)
    counts[counts == 0] = 1.0
    M = M / counts
    w = np.array([GROUP_WEIGHTS[g] for g in groups])

    W0 = np.zeros((2, F))
    W0[pos] = 0.5 * (w @ M)
    W0[neg] = -0.5 * (w @ M)
    b = np.zeros(2)
    b[pos] = 0.0
    b[neg] = 0.0

    W1 = M.copy()
    b1 = -CAP * np.ones(H)
    W2 = np.zeros((2, H))
    W2[pos] = -0.5 * w
    W2[neg] = 0.5 * w

    # Threshold left at the cohort mean (b = 0): these features are right-skewed
    # (medians around -0.3), so only roughly the upper third of participants on the
    # blood/membrane-lipid axis score > 0, close to the ~35% CRC prevalence.
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
