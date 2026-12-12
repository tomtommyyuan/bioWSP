import numpy as np

# Hand-set model: faecal "host-derived lipid" index.
#
# Idea: a colorectal carcinoma bleeds (occult blood) and sheds large numbers of
# epithelial cells into the lumen; advanced adenomas and healthy mucosa do so far
# less. Blood plasma / lipoproteins / erythrocyte and epithelial membranes bring
# host phospholipids (diacyl PC, PE, ether/plasmalogen PC/PE), sphingomyelins,
# ceramides / glucosylceramides and PUFA cholesteryl esters (CE 20:4, 22:6 ...)
# into stool. Dietary / bacterial neutral lipids (DG, MG, TG) are far more
# diet-dependent and are given little or no weight.
#
# Each lipid family is averaged into one group score (inputs are standardized,
# heavily right-skewed). The group score is used linearly but softly capped at
# CAP (min(s, CAP) = s - relu(s - CAP)) through one hidden ReLU unit per group,
# so a single extreme family cannot dominate the ranking.

CAP = 2.0
THRESH = -0.10  # group-mean level at which score crosses 0 (~upper third positive)


def _group(name):
    n = name.strip()
    if n.startswith("Cholesterol sulfate"):
        return "chs"
    if n.startswith("GlcCer"):
        return "glccer"
    if n.startswith("Cer("):
        return "cer"
    if n.startswith("CE("):
        return "ce_pufa" if any(t in n for t in ("20:4", "20:5", "22:4", "22:5", "22:6")) else "ce"
    if n.startswith("PC(O-") or n.startswith("PC(P-") or n.startswith("PE(O-") or n.startswith("PE(P-"):
        return "ether"
    if n.startswith("PC(") or n.startswith("PC "):
        return "pc"
    if n.startswith("PE("):
        return "pe"
    if n.startswith("SM(d18:0"):
        return "dhsm"
    if n.startswith("SM("):
        return "sm"
    if n.startswith("DG"):
        return "dg"
    if n.startswith("MG"):
        return "mg"
    if n.startswith("TG"):
        return "tg"
    return None


GROUP_W = {
    "pc": 1.0,
    "pe": 0.8,
    "ether": 0.8,
    "sm": 0.9,
    "dhsm": 0.4,
    "cer": 0.5,
    "glccer": 0.5,
    "ce_pufa": 0.8,
    "ce": 0.5,
    "chs": 0.1,
    "tg": 0.15,
    "dg": 0.0,
    "mg": 0.0,
}


def build(features, classes):
    F = len(features)
    groups = [g for g in GROUP_W if GROUP_W[g] != 0.0]
    members = {g: [] for g in groups}
    for i, f in enumerate(features):
        g = _group(f)
        if g in members:
            members[g].append(i)
    groups = [g for g in groups if members[g]]

    H = len(groups)
    pos = classes.index("crc")
    neg = 1 - pos

    W0 = np.zeros((2, F))
    W1 = np.zeros((H, F))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    total = 0.0
    for h, g in enumerate(groups):
        idxs = members[g]
        w = GROUP_W[g]
        total += w
        avg = np.zeros(F)
        avg[idxs] = 1.0 / len(idxs)
        # linear part: +w/2 on crc, -w/2 on ctrl -> score gets w * s_g
        W0[pos] += 0.5 * w * avg
        W0[neg] -= 0.5 * w * avg
        # cap: subtract w * relu(s_g - CAP)
        W1[h] = avg
        b1[h] = -CAP
        W2[pos, h] = -0.5 * w
        W2[neg, h] = 0.5 * w

    b = np.zeros(2)
    b[pos] = -0.5 * total * THRESH
    b[neg] = 0.5 * total * THRESH
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
