"""Hand-written marker-gene classifier for 7 CITE-seq-defined PBMC types.

Every number below is a hand-chosen constant from prior knowledge of immune-cell
gene expression; nothing is fit to data.

Structure
---------
Hidden layer (H units) = lineage / program "gates":
    each unit is relu(sum_g w_g * x_g - threshold) over a hand-picked marker set,
    i.e. a soft "is this program on?" detector.
Linear part W0 = direct per-class marker evidence (positive and negative genes).
W2 routes the gate units to the classes.
"""
import numpy as np

CLASSES = ["B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
           "CD8_naive_T", "CD4_naive_T", "Treg"]

# ---------------------------------------------------------------------------
# Gene programs (marker sets).  value = relative weight of the gene in program.
# ---------------------------------------------------------------------------
PROGRAMS = {
    # pan-lineage programs
    "B": {"MS4A1": 1.0, "CD79A": 1.0, "CD79B": 0.8, "CD19": 0.6, "BANK1": 0.8,
          "CD22": 0.6, "IGHM": 0.6, "IGHD": 0.5, "TCL1A": 0.5, "VPREB3": 0.6,
          "FCRLA": 0.6, "BLK": 0.6, "FCER2": 0.4, "PAX5": 0.6, "CD72": 0.4,
          "TNFRSF13C": 0.5, "IGKC": 0.4, "SPIB": 0.4, "RALGPS2": 0.5},
    "MONO": {"CD14": 1.0, "LYZ": 0.8, "S100A8": 0.8, "S100A9": 0.8, "FCN1": 1.0,
             "VCAN": 1.0, "CST3": 0.5, "MNDA": 0.8, "CSF3R": 0.6, "CD68": 0.5,
             "FGL2": 0.4, "S100A12": 0.8, "LGALS2": 0.4, "MS4A6A": 0.6,
             "CTSS": 0.5, "CEBPD": 0.5,
             "SERPINA1": 0.6, "AIF1": 0.4, "LST1": 0.3, "PSAP": 0.3},
    "NK": {"NKG7": 0.8, "GNLY": 1.0, "KLRD1": 0.8, "KLRF1": 1.0, "NCAM1": 0.8,
           "PRF1": 0.8, "GZMB": 0.6, "FCGR3A": 0.6, "SH2D1B": 0.8, "KLRC1": 0.5,
           "SPON2": 0.6, "FGFBP2": 0.5, "TYROBP": 0.6, "FCER1G": 0.5,
           "CTSW": 0.4, "GZMA": 0.4, "CST7": 0.4, "TXK": 0.2, "IL2RB": 0.5,
           "CLIC3": 0.4, "AREG": 0.3, "XCL2": 0.3, "HOPX": 0.3},
    "T": {"CD3E": 1.0, "CD3D": 1.0, "CD3G": 0.8, "TRAC": 1.0, "TRBC1": 0.6,
          "TRBC2": 0.8, "CD5": 0.6, "CD6": 0.6, "CD28": 0.6,
          "BCL11B": 0.6, "TRAT1": 0.6, "CD27": 0.3, "LDHB": 0.2},
    # T-cell sub-programs
    "CD8": {"CD8A": 1.0, "CD8B": 1.2, "LINC02446": 0.6, "CRTAM": 0.2,
            "S100B": 0.3, "KLRK1": 0.3, "CD248": 0.2, "NELL2": 0.2},
    "CD4": {"CD4": 1.0, "CD40LG": 1.0, "TSHZ2": 0.5, "ANKRD55": 0.4,
            "FOXP3": 0.2, "ICOS": 0.3, "MAL": 0.4, "TNFRSF4": 0.2,
            "CTLA4": 0.2, "CCR4": 0.2, "GATA3": 0.2, "IL6ST": 0.2,
            "FAAH2": 0.2},
    "NAIVE": {"CCR7": 0.4, "SELL": 0.4,"LEF1": 0.8, "TCF7": 0.2, "LRRN3": 1.0,
              "NOSIP": 0.6, "PIK3IP1": 0.6, "FHIT": 0.8, "BACH2": 0.5,
              "PRKCA": 0.4, "TXK": 0.2, "SATB1": 0.4, "NELL2": 0.4,
              "SERINC5": 0.3, "CHRM3-AS2": 0.6, "MYC": 0.2, "EEF1A1": 0.2,
              "TPT1": 0.1, "SOX4": 0.4, "ACTN1": 0.5, "CR2": 0.3,
              "TSHZ2": 0.5, "ADTRP": 0.3},
    "MEMORY": {"S100A4": 1.0, "ANXA1": 0.8, "KLRB1": 0.8, "AQP3": 0.6,
               "LGALS1": 0.6, "IL32": 0.6, "ITGB1": 0.8, "AHNAK": 0.5,
               "LMNA": 0.4, "TIMP1": 0.4, "SH3BGRL3": 0.3, "CRIP1": 0.4,
               "GZMK": 0.4, "CCL5": 0.3, "CD99": 0.2, "PLP2": 0.3,
               "LGALS3": 0.3, "EMP3": 0.3, "VIM": 0.3,
               "PTGER2": 0.3, "MAF": 0.3, "CD58": 0.3,
               "HOPX": 0.3, "IFNGR1": 0.2, "TNFRSF4": 0.2, "PRDM1": 0.3,
               "S100A11": 0.5, "S100A10": 0.4, "ANXA2": 0.4, "CCR6": 0.4,
               "CXCR3": 0.3, "CXCR6": 0.3, "RORA": 0.3, "GATA3": 0.2,
               "CTSH": 0.2, "TOX": 0.2},
    "TREG": {"FOXP3": 2.5, "IL2RA": 1.5, "RTKN2": 1.5, "CTLA4": 0.8,
             "IKZF2": 1.2, "FCRL3": 0.3, "TIGIT": 0.6, "LAIR2": 0.8,
             "BATF": 0.3, "DUSP4": 0.3, "CCR4": 0.2, "TNFRSF18": 0.4,
             "AC133644.2": 0.8, "LINC01943": 0.3, "F5": 0.4, "HACD1": 0.3,
             "TRIB1": 0.2, "PHLDA1": 0.3, "CCR8": 0.3, "TNFRSF1B": 0.4,
             "MAGEH1": 0.5, "ENTPD1": 0.3, "LRRC32": 0.3, "IL7R": -1.5},
    # core Treg genes for the co-expression gate (hidden unit); IL7R (CD127)
    # counts against, since Tregs are CD127-low.
    "TREGCORE": {"FOXP3": 1.0, "IL2RA": 0.8, "RTKN2": 0.8, "IKZF2": 0.7,
                 "CTLA4": 0.5, "FCRL3": 0.2, "LAIR2": 0.5, "TIGIT": 0.4,
                 "AC133644.2": 0.5, "MAGEH1": 0.3, "TNFRSF1B": 0.2,
                 "IL7R": -0.3},
}


def _missing(features):
    fs = set(features)
    out = []
    for p, genes in PROGRAMS.items():
        for g in genes:
            if g not in fs:
                out.append((p, g))
    return out


def build(features, classes):
    assert list(classes) == CLASSES, classes
    idx = {g: i for i, g in enumerate(features)}
    G = len(features)
    C = len(classes)
    ci = {c: i for i, c in enumerate(classes)}

    def prog_vec(name):
        """Average-normalised marker vector of one program (sum of |w| = 1)."""
        v = np.zeros(G)
        genes = PROGRAMS[name]
        tot = sum(abs(w) for g, w in genes.items() if g in idx)
        for g, w in genes.items():
            if g in idx:
                v[idx[g]] += w / tot
        return v

    P = {k: prog_vec(k) for k in PROGRAMS}

    # ---------------- linear part ----------------
    # logit_c = sum_p A[c, p] * score_p  (score_p = weighted mean expression).
    # Typical score of a program that is ON: ~1.0-2.0; OFF: ~0-0.2.
    A = {
        "B_cell":        {"B": 6, "T": -3, "MONO": -2, "NK": -2},
        "CD14_monocyte": {"MONO": 6, "T": -3, "B": -2, "NK": -3},
        "NK_cell":       {"NK": 6, "T": -4, "B": -2, "MONO": -2, "CD4": -1},
        "CD4_memory_T":  {"T": 4, "CD4": 3, "CD8": -3, "MEMORY": 3,
                          "NAIVE": -2, "TREG": -1.5, "NK": -2},
        # CD8 memory (CD45RO+) cells were excluded from the data, so every
        # CD8+ T cell here is "CD8_naive_T" -- including CD45RA+ TEMRA cells,
        # which look cytotoxic/NK-like.  Hence: T + CD8 drive this class, and
        # the memory / NK programs are barely penalised.
        "CD8_naive_T":   {"T": 4, "CD8": 6, "CD4": -3, "NAIVE": 1.5,
                          "MEMORY": 0.5, "TREG": -1},
        "CD4_naive_T":   {"T": 4, "CD4": 3, "CD8": -3, "NAIVE": 3,
                          "MEMORY": -2, "TREG": -1.5, "NK": -2},
        "Treg":          {"T": 4, "CD4": 3, "CD8": -3, "TREG": 8,
                          "MEMORY": 1.5, "NK": -2},
    }
    # biases (roughly log-prior + offsets)
    bias = {"B_cell": 0.0, "CD14_monocyte": 0.0, "NK_cell": 0.0,
            "CD4_memory_T": 0.75, "CD8_naive_T": -0.8, "CD4_naive_T": 0.0,
            "Treg": -0.5}
    # Monocytes express CD4 mRNA and many "memory" genes (S100A4, ANXA1,
    # LGALS1, VIM, ...): every T class is explicitly penalised for myeloid
    # and B-cell programs.
    for c in ["CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg"]:
        A[c]["MONO"] = A[c].get("MONO", 0) - 2
        A[c]["B"] = A[c].get("B", 0) - 2

    W0 = np.zeros((C, G))
    b = np.zeros(C)
    for c, terms in A.items():
        for p, a in terms.items():
            W0[ci[c]] += a * P[p]
        b[ci[c]] = bias[c]

    # ---------------- hidden "gate" units ----------------
    # Each unit: relu(sum_g w_g x_g - thr), with raw (un-normalised) gene
    # weights so the threshold reads as "summed log-expression".
    hidden = []  # (gene-weights dict, threshold, {class: out weight})
    # Treg co-expression: one stray marker (e.g. TIGIT or CTLA4 in an
    # activated memory cell) stays under threshold; FOXP3 plus a second
    # Treg gene crosses it.
    hidden.append((PROGRAMS["TREGCORE"], 0.7,
                   {"Treg": 3.0, "CD4_memory_T": -0.5, "CD4_naive_T": -1.0}))

    H = len(hidden)
    W1 = np.zeros((H, G))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for h, (genes, thr, outs) in enumerate(hidden):
        for g, w in genes.items():
            if g in idx:
                W1[h, idx[g]] += w
        b1[h] = -thr
        for c, w in outs.items():
            W2[ci[c], h] = w

    return {"W0": W0, "b": b, "W1": W1, "b1": b1, "W2": W2}


if __name__ == "__main__":
    feats = open("features.txt").read().split("\n")
    feats = [f for f in feats if f]
    print("missing:", _missing(feats))
