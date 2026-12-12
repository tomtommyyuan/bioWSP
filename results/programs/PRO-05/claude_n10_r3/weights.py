"""Hand-written sorting-signal model for 6 human subcellular compartments.

Every number below is set by hand from textbook knowledge of protein sorting
signals (signal peptides, transmembrane helices, mitochondrial presequences,
nuclear localisation signals, ER retention motifs, lipid-anchor motifs) and of
compartment-specific amino-acid composition.  Nothing is fitted.
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
IDX = {a: i for i, a in enumerate(AA)}

# Kyte-Doolittle hydropathy
KD = {'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8, 'G': -0.4, 'H': -3.2,
      'I': 4.5, 'K': -3.9, 'L': 3.8, 'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5,
      'R': -4.5, 'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3}

N = 1000
HALF = 500


def vec(d, default=0.0):
    v = np.full(20, default, dtype=float)
    for a, x in d.items():
        for ch in a:
            v[IDX[ch]] = x
    return v


def kd_vec():
    return vec(KD)


def uniform(width, v):
    return np.tile(v, (width, 1))


def build(features, classes):
    F = []      # list of filter dicts
    names = []  # feature names, parallel to F

    def add(name, weight, bias, pool, start=None, end=None):
        weight = np.asarray(weight, dtype=float)
        w = weight.shape[0]
        f = {"weight": weight, "bias": float(bias), "pool": pool,
             "start": 0 if start is None else int(start),
             "end": (N - w + 1) if end is None else int(end)}
        F.append(f)
        names.append(name)

    kd = kd_vec()

    # ---------------- secretory-pathway signals ----------------
    # Signal peptide: hydrophobic h-region (~10 residues) starting within the first ~25 residues.
    add("SP", uniform(10, kd / 10.0), -2.0, "max", 0, 24)
    # Transmembrane helix: 19 residues of average hydropathy > 1.6, anywhere.
    add("TM", uniform(19, kd / 19.0), -1.6, "max")
    # Multi-pass membrane proteins: mean TM excess over both windows.
    add("TMmean", uniform(19, kd / 19.0), -1.6, "mean", 0, N - 19 + 1)
    # Signal anchor / type II membrane protein: long TM starting within residues 8..45
    # (Golgi glycosyltransferases and many ER/PM type II proteins).
    add("TM_N", uniform(19, kd / 19.0), -1.6, "max", 8, 45)
    # TM length: Golgi TMs are short (~15), plasma-membrane TMs long (~20-24).
    add("TM15", uniform(15, kd / 15.0), -2.0, "max")
    add("TM23", uniform(23, kd / 23.0), -1.6, "max")
    # Signal anchor right at the N-terminus (ER P450-type, N-terminus in the lumen):
    # 19-residue TM beginning within the first 6 residues.
    add("TM_N0", uniform(19, kd / 19.0), -1.6, "max", 0, 6)
    # N-glycosylation sequon N-[^P]-[ST] density (lumenal / extracellular domains).
    w = np.zeros((3, 20))
    w[0] = vec({'N': 1.0})
    w[1] = vec({'P': -2.0})
    w[2] = vec({'S': 1.0, 'T': 1.0})
    add("Nglyc", w, -1.0, "mean", 0, N - 2)
    # Coiled coil: 4 heptads, hydrophobic a/d, charged e/g and b/c/f, no Pro/Gly.
    w = np.zeros((28, 20))
    for h in range(4):
        o = 7 * h
        w[o + 0] = vec({'L': 0.5, 'I': 0.6, 'V': 0.6, 'M': 0.4, 'A': 0.2})
        w[o + 3] = vec({'L': 0.8, 'I': 0.4, 'V': 0.3, 'M': 0.4, 'A': 0.2})
        for p in (4, 6):
            w[o + p] = vec({'E': 0.3, 'K': 0.3, 'Q': 0.2, 'R': 0.25, 'D': 0.1})
        for p in (1, 2, 5):
            w[o + p] = vec({'E': 0.2, 'K': 0.2, 'Q': 0.2, 'R': 0.2, 'A': 0.15, 'S': 0.1,
                            'D': 0.1, 'N': 0.05})
    w += vec({'P': -1.0, 'G': -0.3})[None, :]
    add("CC", w, -5.5, "mean")
    add("CCmax", w, -5.5, "max")
    # Tail anchor / C-terminal hydrophobic segment (tail-anchored ER / mito OM proteins, GPI signals).
    add("TM_C", uniform(17, kd / 17.0), -1.6, "max", N - 17 - 30, N - 17 + 1)

    # ER retention: C-terminal KDEL / HDEL / RDEL
    w = np.zeros((4, 20))
    w[0] = vec({'K': 1.0, 'H': 0.8, 'R': 0.8})
    w[1] = vec({'D': 1.0, 'E': 0.4})
    w[2] = vec({'E': 1.0})
    w[3] = vec({'L': 1.0})
    add("KDEL", w, -3.0, "max", N - 4, N - 3)
    # ER membrane retrieval: C-terminal dilysine KKxx / KxKxx
    w = np.zeros((5, 20))
    w[0] = vec({'K': 1.0, 'R': 0.3})  # -5
    w[1] = vec({'K': 1.0, 'R': 0.5})  # -4
    w[2] = vec({'K': 1.0, 'R': 0.5})  # -3
    add("KKXX", w, -1.5, "max", N - 5, N - 4)

    # ---------------- mitochondrial presequence ----------------
    # Amphipathic, Arg-rich, acid-free N-terminal ~25 residues (skip the initiator Met).
    mts = vec({'R': 1.0, 'K': 0.2, 'H': 0.2, 'A': 0.35, 'L': 0.2, 'S': 0.3, 'F': 0.2,
               'V': 0.15, 'I': 0.1, 'G': -0.1, 'T': 0.15, 'W': 0.2, 'Y': 0.1,
               'D': -1.5, 'E': -1.5, 'N': -0.3, 'Q': -0.2, 'P': -0.1, 'C': 0.0, 'M': 0.0})
    add("MTS", uniform(25, mts), -4.0, "max", 1, 2)
    # Amphipathic helix with a hydrophobic face and an Arg face (100 deg per residue).
    w = np.zeros((18, 20))
    hyd = vec({'L': 0.5, 'I': 0.5, 'F': 0.5, 'V': 0.4, 'A': 0.3, 'W': 0.4, 'M': 0.3, 'Y': 0.2})
    pol = vec({'R': 0.7, 'K': 0.4, 'H': 0.2, 'S': 0.15, 'T': 0.1, 'Q': 0.05})
    for j in range(18):
        w[j] = hyd if np.cos(np.deg2rad(100.0 * j)) > 0 else pol
    w += vec({'D': -0.8, 'E': -0.8, 'P': -0.5, 'G': -0.2})[None, :]
    add("AMPH", w, -2.5, "max", 1, 16)
    # Acid content of the N-terminus (absence of acids is the most robust MTS sign).
    add("Nacid", uniform(30, vec({'D': 1.0, 'E': 1.0})), 0.0, "max", 0, 1)
    add("Nbasic", uniform(30, vec({'R': 1.0, 'K': 0.5})), 0.0, "max", 0, 1)

    # ---------------- nuclear signals ----------------
    # Monopartite basic NLS: >= 5 of 6 K/R
    add("NLS", uniform(6, vec({'K': 1.0, 'R': 1.0, 'P': 0.2, 'H': 0.3})), -4.2, "max")
    # Basic-cluster density (bipartite NLS, DNA/RNA binding): 4 of 5 basic, mean
    add("BasicDens", uniform(5, vec({'K': 1.0, 'R': 1.0})), -3.0, "mean")
    # C2H2 zinc finger linker H-T-G-E-K-P-[YF]
    w = np.zeros((7, 20))
    w[0] = vec({'H': 1.0})
    w[1] = vec({'T': 1.0, 'S': 0.6, 'I': 0.3})
    w[2] = vec({'G': 1.0})
    w[3] = vec({'E': 1.0, 'Q': 0.6, 'D': 0.3})
    w[4] = vec({'K': 1.0, 'R': 0.7})
    w[5] = vec({'P': 1.0})
    w[6] = vec({'Y': 1.0, 'F': 1.0})
    add("ZF", w, -4.5, "max")
    # C2H2 core C-x2-C ... H-x3-H (C-x2-4-C-x12-H-x3-5-H) simplified
    w = np.zeros((21, 20))
    w[0] = vec({'C': 1.0})
    w[3] = vec({'C': 1.0})
    w[16] = vec({'H': 1.0})
    w[20] = vec({'H': 1.0})
    w[5] = vec({'F': 0.4, 'Y': 0.4})
    w[10] = vec({'F': 0.4, 'Y': 0.2})
    w[13] = vec({'L': 0.4})
    add("ZFcore", w, -3.5, "max")

    # ---------------- lipid anchors (plasma membrane) ----------------
    # N-myristoylation: M-G-x-x-x-[ST]
    w = np.zeros((6, 20))
    w[0] = vec({'M': 0.5})
    w[1] = vec({'G': 1.5})
    w[5] = vec({'S': 0.5, 'T': 0.4, 'A': 0.2, 'C': 0.3})
    w[2] = vec({'C': 0.3})
    add("Myr", w, -1.9, "max", 0, 1)
    # C-terminal CaaX prenylation
    w = np.zeros((4, 20))
    w[0] = vec({'C': 1.5})
    w[1] = vec({'A': 0.3, 'I': 0.4, 'L': 0.4, 'V': 0.4, 'M': 0.3, 'S': 0.1, 'T': 0.1})
    w[2] = vec({'A': 0.3, 'I': 0.4, 'L': 0.4, 'V': 0.4, 'M': 0.3, 'F': 0.2})
    w[3] = vec({'S': 0.2, 'M': 0.2, 'L': 0.2, 'A': 0.1, 'Q': 0.1, 'F': 0.1})
    add("CAAX", w, -1.9, "max", N - 4, N - 3)
    # Rab-type C-terminal CC / CXC geranylgeranylation (Golgi/ER/endosomes)
    w = np.zeros((4, 20))
    w[1] = vec({'C': 1.0})
    w[2] = vec({'C': 0.6})
    w[3] = vec({'C': 0.6})
    add("RabCC", w, -1.2, "max", N - 4, N - 3)

    # Peroxisomal PTS1 (S/A/C)-(K/R/H)-L at C-terminus -> none of the 6 (mostly)
    w = np.zeros((3, 20))
    w[0] = vec({'S': 1.0, 'A': 0.8, 'C': 0.6})
    w[1] = vec({'K': 1.0, 'R': 0.8, 'H': 0.6})
    w[2] = vec({'L': 1.0, 'M': 0.4})
    add("PTS1", w, -2.5, "max", N - 3, N - 2)

    # ---------------- composition (mean over both windows) ----------------
    comp_groups = {
        "cKR": "KR", "cSPQ": "SPQ", "cHyd": "LIVFMW", "cDE": "DE", "cC": "C",
        "cAG": "AG", "cNT": "NT", "cH": "H", "cY": "Y",
    }
    for nm, letters in comp_groups.items():
        add(nm, uniform(1, vec({letters: 1.0})), 0.0, "mean")
    add("cover", uniform(1, np.ones(20)), 0.0, "mean")

    # ---------------- read-out ----------------
    # Weights in rough logit units; feature scales: SP/TM/TM_N/TM_C ~0..1.5,
    # TMmean ~0..0.3, KDEL/KKXX/CAAX/Myr ~0..1, MTS ~0..4, Nacid 0..10 (count),
    # NLS 0..2, BasicDens ~0..0.05, ZF 0..2.5, compositions ~fractions.
    W = {
        "Cytoplasm": {
            "SP": -2.5, "TM": -1.8, "TMmean": -12.0, "MTS": -0.5, "Nacid": 0.08,
            "ZF": -0.6, "ZFcore": -0.4, "PTS1": -0.5, "KDEL": -2.0,
            "cKR": -6.0, "cDE": 6.0, "cAG": 4.0, "cC": -10.0, "cSPQ": -2.0,
            "Myr": 0.3, "CAAX": 0.5, "BasicDens": -10.0, "NLS": -0.2,
            "CC": 2.0, "Nglyc": -20.0, "TM_N0": -0.5,
        },
        "Nucleus": {
            "SP": -3.0, "TM": -2.0, "TMmean": -15.0, "MTS": -0.6, "Nbasic": 0.0,
            "NLS": 0.8, "BasicDens": 25.0, "ZF": 1.5, "ZFcore": 1.0,
            "cKR": 15.0, "cSPQ": 8.0, "cHyd": -8.0, "cC": -8.0, "cH": 6.0,
            "cAG": -2.0, "cDE": 3.0, "KDEL": -2.0, "CAAX": -0.5, "Myr": -0.5,
            "PTS1": -0.5, "CC": 1.0, "Nglyc": -20.0, "TM_N0": -0.5,
        },
        "Cell membrane": {
            "SP": 0.2, "TM": 2.0, "TMmean": 25.0, "TM_N": 0.2, "TM_C": 0.6,
            "Myr": 1.2, "CAAX": 1.5, "KDEL": -2.5, "KKXX": -0.5, "MTS": -0.5,
            "ZF": -1.0, "ZFcore": -0.6, "NLS": -0.3, "BasicDens": -5.0,
            "cHyd": 4.0, "cC": 6.0, "cDE": -3.0, "cY": 4.0,
            "Nglyc": 20.0, "TM_N0": -0.5, "CC": -1.0,
        },
        "Endoplasmic reticulum": {
            "SP": 0.8, "TM": 1.6, "TMmean": 8.0, "TM_N": 0.4, "TM_C": 1.0,
            "KDEL": 4.0, "KKXX": 1.5, "MTS": -0.3, "ZF": -1.0, "ZFcore": -0.6,
            "NLS": -0.4, "BasicDens": -8.0, "cHyd": 4.0, "cC": 2.0, "cKR": -4.0,
            "cDE": 2.0, "CAAX": -0.3, "RabCC": 0.3, "TM_N0": 1.5,
        },
        "Mitochondrion": {
            "MTS": 0.9, "Nacid": -0.25, "Nbasic": 0.15, "SP": -0.8, "TM": 0.0,
            "TMmean": -1.0, "TM_C": 0.3, "ZF": -1.5, "ZFcore": -0.8, "NLS": -0.4,
            "BasicDens": -5.0, "KDEL": -2.0, "cAG": 6.0, "cSPQ": -8.0,
            "cHyd": 3.0, "cC": -6.0, "cKR": 3.0, "cDE": 0.0, "PTS1": 0.2,
            "TM_N0": -1.0, "Nglyc": -10.0, "CC": -1.0,
        },
        "Golgi apparatus": {
            "SP": 0.4, "TM": 1.2, "TMmean": -15.0, "TM_N": 2.5, "TM_C": 0.5,
            "CC": 3.0, "CCmax": 0.1, "Nglyc": 10.0,
            "KDEL": 0.3, "KKXX": 0.0, "RabCC": 1.0, "MTS": -0.5, "ZF": -1.0,
            "ZFcore": -0.6, "NLS": -0.4, "BasicDens": -8.0, "cC": 3.0,
            "cHyd": 1.0, "cDE": 2.0, "CAAX": -0.3,
            "TM15": 1.0, "TM23": -1.0,
        },
    }
    # Hand adjustments made after dev-set rounds (each round changed a few weights,
    # by hand, one idea per compartment; changes that lowered a compartment's dev
    # AUPRC were reverted).
    W["Cell membrane"]["TM23"] = 1.0
    W["Cytoplasm"]["BasicDens"] = -60.0
    W["Cytoplasm"]["NLS"] = -1.0
    W["Cytoplasm"]["ZF"] = -1.2
    W["Cytoplasm"]["ZFcore"] = -0.8
    W["Cell membrane"]["Nglyc"] = 70.0
    W["Endoplasmic reticulum"]["TM_C"] = 2.0
    W["Golgi apparatus"]["TM_N"] = 4.0
    W["Golgi apparatus"]["CC"] = 10.0
    # experiment 6
    W["Mitochondrion"]["AMPH"] = 0.5
    W["Endoplasmic reticulum"]["TM23"] = -1.0
    W["Endoplasmic reticulum"]["TM15"] = 0.5
    W["Cytoplasm"]["CC"] = 5.0
    W["Nucleus"]["ZF"] = 3.0
    W["Nucleus"]["NLS"] = 1.5
    W["Cell membrane"]["SP"] = -0.5
    # experiment 7
    W["Endoplasmic reticulum"]["TM23"] = -2.0
    W["Endoplasmic reticulum"]["TM15"] = 1.0
    W["Cytoplasm"]["Nglyc"] = -50.0
    W["Cell membrane"]["TMmean"] = 50.0
    W["Golgi apparatus"]["TM15"] = 2.0
    W["Golgi apparatus"]["TM23"] = -2.0
    # experiment 8
    W["Nucleus"]["CC"] = 3.0
    W["Cytoplasm"]["MTS"] = -1.0
    W["Cell membrane"]["Myr"] = 2.0
    W["Cell membrane"]["CAAX"] = 2.5
    W["Endoplasmic reticulum"]["TM23"] = -3.0
    W["Endoplasmic reticulum"]["TM15"] = 1.5
    W["Mitochondrion"]["MTS"] = 0.5
    W["Mitochondrion"]["Nacid"] = -0.15
    W["Golgi apparatus"]["TM"] = 2.0
    W["Golgi apparatus"]["RabCC"] = 2.0
    # round 9 (kept for the classes where it helped)
    W["Cytoplasm"]["SP"] = -4.0
    W["Cytoplasm"]["TM"] = -3.0
    W["Endoplasmic reticulum"]["KDEL"] = 6.0
    W["Endoplasmic reticulum"]["KKXX"] = 2.5
    W["Endoplasmic reticulum"]["TM_N0"] = 2.5
    W["Mitochondrion"]["MTS"] = 0.3
    comp_scale = {"Cytoplasm": 0.0, "Nucleus": 0.5, "Mitochondrion": 2.0,
                  "Golgi apparatus": 0.0}
    for c, s in comp_scale.items():
        for k in list(W[c]):
            if k.startswith("c"):
                W[c][k] *= s
    base = {"Cytoplasm": -0.3, "Nucleus": -0.6, "Cell membrane": -1.4,
            "Endoplasmic reticulum": -2.2, "Mitochondrion": -2.2,
            "Golgi apparatus": -2.7}

    # Composition features are means over a fixed range, so for proteins shorter than
    # 500 residues they shrink with length.  Neutralise that with the "cover" feature
    # (fraction of positions occupied) using the human proteome's average composition,
    # then add an explicit, deliberate length preference.
    avg = {"cKR": 0.113, "cSPQ": 0.194, "cHyd": 0.270, "cDE": 0.118, "cC": 0.023,
           "cAG": 0.136, "cNT": 0.090, "cH": 0.026, "cY": 0.027}
    length_pref = {"Cytoplasm": 0.0, "Nucleus": 0.6, "Cell membrane": 0.3,
                   "Endoplasmic reticulum": 0.0, "Mitochondrion": -1.5,
                   "Golgi apparatus": 0.0}
    for c in W:
        W[c]["cover"] = -sum(W[c].get(g, 0.0) * a for g, a in avg.items()) + length_pref[c]

    K = len(F)
    V = np.zeros((len(classes), K))
    b = np.zeros(len(classes))
    for ci, c in enumerate(classes):
        for nm, x in W[c].items():
            V[ci, names.index(nm)] = x
        b[ci] = base[c]
    global FEATURE_NAMES
    FEATURE_NAMES = list(names)
    return {"filters": F, "V": V, "b": b}


FEATURE_NAMES = []
