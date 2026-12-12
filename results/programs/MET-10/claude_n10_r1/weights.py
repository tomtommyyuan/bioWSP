import numpy as np

# Hand-set lipid-class weights for CRC vs (control or advanced adenoma) from faecal lipids.
# Rationale: a bleeding / cell-shedding tumour adds host-derived lipids to stool
# (blood lipoprotein cholesteryl esters, membrane phospholipids, sphingomyelins,
# ceramides, plasmalogens), while triglycerides are mostly dietary/unabsorbed fat.

GROUP_W = {
    "CE": 2.0,      # cholesteryl esters, esp. polyunsaturated = plasma lipoprotein / blood
    "PC": 1.0,       # diacyl phosphatidylcholines: membranes, blood, mucus
    "PC_ether": 1.0, # ether / plasmalogen PC: host cell membranes (not bacterial)
    "PE": 0.5,
    "PE_ether": 0.5,
    "SM": 1.0,     # sphingomyelin: host-only (bacteria make little), blood/cells
    "Cer": 0.5,
    "GlcCer": 0.5,
    "CholS": 0.0,
    "DG": 0.0,
    "MG": 0.0,
    "TG": -1.0,
}

# Clip each group mean to this range via the hidden layer (robust to the heavy right tails).
CLIP_LO, CLIP_HI = -1.0, 4.0
BIAS = 1.5


def group_of(f):
    if f.startswith("Cholesterol sulfate"):
        return "CholS"
    if f.startswith("CE("):
        return "CE"
    if f.startswith("GlcCer"):
        return "GlcCer"
    if f.startswith("Cer("):
        return "Cer"
    if f.startswith("SM("):
        return "SM"
    if f.startswith("PC(O-") or f.startswith("PC(P-"):
        return "PC_ether"
    if f.startswith("PE(O-") or f.startswith("PE(P-"):
        return "PE_ether"
    if f.startswith("PC("):
        return "PC"
    if f.startswith("PE("):
        return "PE"
    if f.startswith("DG"):
        return "DG"
    if f.startswith("MG"):
        return "MG"
    if f.startswith("TG"):
        return "TG"
    raise ValueError(f)


def build(features, classes):
    n = len(features)
    groups = {}
    for i, f in enumerate(features):
        groups.setdefault(group_of(f), []).append(i)
    names = sorted(g for g in groups if GROUP_W.get(g, 0.0) != 0.0)
    H = 2 * len(names)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((2, H))
    const = 0.0
    for k, g in enumerate(names):
        idx = groups[g]
        avg = np.zeros(n)
        avg[idx] = 1.0 / len(idx)
        w = GROUP_W[g]
        # clip(m, lo, hi) = lo + relu(m - lo) - relu(m - hi)
        W1[2 * k] = avg
        b1[2 * k] = -CLIP_LO
        W1[2 * k + 1] = avg
        b1[2 * k + 1] = -CLIP_HI
        W2[1, 2 * k] = w
        W2[1, 2 * k + 1] = -w
        const += w * CLIP_LO
    W0 = np.zeros((2, n))
    b = np.array([0.0, const + BIAS])
    if H == 0:
        return {"W0": W0, "b": b}
    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}
