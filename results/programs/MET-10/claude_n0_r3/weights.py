import numpy as np

# Hand-set, knowledge-based linear model for faecal lipids: CRC vs (control or advanced adenoma).
#
# Rationale: a carcinoma (unlike most adenomas) bleeds occult blood and sheds large numbers of
# exfoliated, rapidly turning-over tumour cells into the lumen. Both bring host membrane and
# lipoprotein lipids into stool: phosphatidylcholines, sphingomyelins, cholesteryl esters (the
# core of plasma LDL/HDL), ether/plasmalogen phospholipids, PE and ceramides. Tumour tissue
# itself is enriched in PC, SM and ceramides and in arachidonate-containing phospholipids.
# Triacylglycerols in stool are mostly dietary / bacterial residue and are not tumour derived,
# so they get a small negative weight (they dilute the host-derived share of the lipid pool).

# Total weight each lipid class contributes to the score (spread evenly over its members,
# because members of one class are strongly correlated and act as one signal).
CLASS_TOTAL = {
    "PC": 1.0,       # diacyl PC: blood, cell membranes, tumour-enriched
    "SM": 1.0,       # sphingomyelin: blood and exfoliated cells
    "CE": 0.8,       # cholesteryl esters: plasma lipoproteins -> occult blood
    "ETHER": 0.6,    # PC/PE O- and P- (plasmalogens): blood cells, tumour cells
    "Cer": 0.6,      # ceramides: tumour tissue / cell turnover
    "PE": 0.5,       # diacyl PE: membranes
    "GlcCer": 0.3,   # glucosylceramides: tumour glycosphingolipid metabolism
    "CholS": 0.2,    # cholesterol sulfate: epithelial origin
    "DG": 0.0,
    "MG": 0.0,
    "TG": -0.25,     # dietary, not tumour derived
}


def lipid_class(name):
    n = name.strip()
    if n.startswith("Cholesterol sulfate"):
        return "CholS"
    if n.startswith("GlcCer"):
        return "GlcCer"
    if n.startswith("Cer"):
        return "Cer"
    if n.startswith("CE("):
        return "CE"
    if n.startswith("SM"):
        return "SM"
    if n.startswith("PC(O-") or n.startswith("PC(P-") or n.startswith("PE(O-") or n.startswith("PE(P-"):
        return "ETHER"
    if n.startswith("PC"):
        return "PC"
    if n.startswith("PE"):
        return "PE"
    if n.startswith("DG"):
        return "DG"
    if n.startswith("MG"):
        return "MG"
    if n.startswith("TG"):
        return "TG"
    return None


def build(features, classes):
    groups = {}
    for i, f in enumerate(features):
        groups.setdefault(lipid_class(f), []).append(i)

    w = np.zeros(len(features))
    for cls, members in groups.items():
        if cls is None:
            continue
        total = CLASS_TOTAL.get(cls, 0.0)
        for i in members:
            w[i] = total / len(members)

    # Small extra weight on arachidonate (20:4) phospholipids/CE: tumour/inflammatory membranes.
    for i, f in enumerate(features):
        c = lipid_class(f)
        if "20:4" in f and c in ("PC", "PE", "ETHER", "CE"):
            w[i] += 0.05

    pos = classes.index("crc")
    neg = 1 - pos
    W0 = np.zeros((2, len(features)))
    W0[pos] = w / 2.0
    W0[neg] = -w / 2.0
    b = np.zeros(2)
    return {"W0": W0, "b": b}
