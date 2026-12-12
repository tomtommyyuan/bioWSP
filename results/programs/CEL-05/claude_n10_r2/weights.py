"""Hand-written PBMC classifier (16 classes).

Model: a shared-variance Gaussian (LDA-style / nearest-centroid) classifier over a panel of
marker genes.  For every marker gene g and class c I wrote down, from prior knowledge of PBMC
scRNA-seq, the expected mean log-normalised expression mu[c, g].  The linear discriminant is

    logit_c = sum_g (mu[c,g] * x_g - mu[c,g]^2 / 2) / var_g  + bias_c

which is linear in x.  No data were used; every number below is written by hand.
"""
import numpy as np

CLS = ["Bn", "Bm", "M14", "M16", "NKd", "NKb", "DC2", "pDC",
       "4N", "4CM", "4EM", "Treg", "8N", "8EM", "MAIT", "gdT"]

GROUPS = {
    "B": ["Bn", "Bm"],
    "M": ["M14", "M16"],
    "MY": ["M14", "M16", "DC2"],
    "NK": ["NKd", "NKb"],
    "CD4": ["4N", "4CM", "4EM", "Treg"],
    "CD8": ["8N", "8EM"],
    "AB": ["4N", "4CM", "4EM", "Treg", "8N", "8EM", "MAIT"],
    "T": ["4N", "4CM", "4EM", "Treg", "8N", "8EM", "MAIT", "gdT"],
    "NAIVE": ["4N", "8N"],
    "CYT": ["8EM", "gdT", "NKd", "NKb"],
}

# gene: default | assignments (later assignments override earlier ones)
TABLE = """
# ---------------- T-cell lineage ----------------
CD3E   0.05 | T=1.8 NK=0.35 w=1.5
CD3D   0.05 | T=2.0 NK=0.35 w=1.5
CD3G   0.03 | T=1.3 NK=0.15 w=1.5
TRAC   0.05 | AB=1.8 gdT=0.5 NK=0.1
TRBC1  0.05 | AB=1.2 gdT=0.4 NK=0.1
TRBC2  0.05 | AB=2.0 gdT=0.7 NK=0.25
BCL11B 0.02 | T=1.0 NK=0.1
CD5    0.02 | CD4=0.8 8N=0.6 8EM=0.4 MAIT=0.5 gdT=0.2
CD6    0.02 | CD4=0.9 8N=0.7 8EM=0.6 MAIT=0.8 gdT=0.4
CD28   0.02 | CD4=0.8 4EM=0.6 8N=0.6 8EM=0.2 MAIT=0.8 gdT=0.1
LCK    0.05 | T=1.4 NK=1.0
CD2    0.05 | T=1.2 4N=0.8 8N=0.8 gdT=1.4 NKd=0.9 NKb=1.1
CD7    0.05 | T=1.3 4N=1.0 4CM=1.0 NK=2.0 gdT=1.8 pDC=0.3
CD247  0.05 | T=1.2 NK=1.6
# ---------------- CD4 vs CD8 ----------------
CD8A   0.03 | 8N=1.5 8EM=1.8 MAIT=0.9 gdT=0.4 NKd=0.3 NKb=0.15 w=3
CD8B   0.03 | 8N=1.6 8EM=1.4 MAIT=0.4 gdT=0.1 w=3
CD4    0.05 | CD4=0.6 M14=0.7 M16=0.6 DC2=0.5 pDC=0.4 MAIT=0.1
CD40LG 0.02 | 4N=0.5 4CM=0.8 4EM=0.7 Treg=0.3 MAIT=0.1 w=1.5
# ---------------- naive / memory / effector ----------------
CCR7   0.05 | 4N=1.3 4CM=0.9 4EM=0.2 Treg=0.8 8N=1.3 8EM=0.1 MAIT=0.2 gdT=0.1 Bn=0.6 Bm=0.5 NKb=0.2
LEF1   0.05 | 4N=1.4 4CM=0.8 4EM=0.2 Treg=0.5 8N=1.5 8EM=0.2 MAIT=0.2 gdT=0.3
TCF7   0.05 | 4N=1.4 4CM=1.0 4EM=0.5 Treg=0.6 8N=1.4 8EM=0.4 MAIT=0.8 gdT=0.7 NKb=0.6 NKd=0.1
SELL   0.05 | 4N=1.2 4CM=0.8 4EM=0.2 Treg=0.6 8N=1.2 8EM=0.2 MAIT=0.3 gdT=0.3 NKb=1.2 NKd=0.3 Bn=1.0 Bm=0.6 M14=0.8 M16=0.1 DC2=0.3 pDC=0.6
IL7R   0.05 | 4N=1.3 4CM=1.8 4EM=1.8 Treg=0.6 8N=0.9 8EM=0.5 MAIT=2.0 gdT=0.7 NKb=0.6 M14=0.1
LTB    0.2  | 4N=2.0 4CM=2.4 4EM=1.8 Treg=2.0 8N=1.7 8EM=0.6 MAIT=1.6 gdT=0.8 B=1.6 NKb=0.8 M14=0.3 M16=0.4 DC2=0.5 pDC=0.6
IL32   0.1  | 4N=1.0 4CM=2.0 4EM=2.6 Treg=2.0 8N=0.8 8EM=2.4 MAIT=2.5 gdT=2.3 NKd=0.9 NKb=1.0
S100A4 0.3  | 4N=0.6 4CM=1.8 4EM=2.4 Treg=1.6 8N=0.5 8EM=2.4 MAIT=2.5 gdT=2.2 NKd=1.7 NKb=1.5 Bn=0.3 Bm=0.9 M14=3.0 M16=3.3 DC2=2.5 pDC=0.6
ANXA1  0.2  | 4N=0.8 4CM=1.6 4EM=2.0 Treg=1.2 8N=0.6 8EM=1.6 MAIT=2.2 gdT=1.6 NKd=1.3 NKb=1.2 B=0.2 M14=1.5 M16=0.8 DC2=0.6 pDC=0.1
ITGB1  0.1  | 4N=0.3 4CM=1.0 4EM=1.2 Treg=1.0 8N=0.2 8EM=0.8 MAIT=1.0 gdT=0.6 Bm=0.8 Bn=0.2 NK=0.3
AQP3   0.03 | 4N=0.4 4CM=1.2 4EM=1.0 Treg=0.6 8N=0.3 8EM=0.3 MAIT=1.0 gdT=0.5
KLRB1  0.05 | 4N=0.2 4CM=0.9 4EM=1.8 Treg=0.6 8N=0.2 8EM=0.9 MAIT=3.0 gdT=1.8 NKd=1.2 NKb=1.3 pDC=0.2
GZMK   0.03 | 4CM=0.2 4EM=1.8 Treg=0.1 8N=0.1 8EM=1.8 MAIT=2.4 gdT=1.2 NKd=0.4 NKb=2.0
CCL5   0.1  | 4N=0.2 4CM=0.6 4EM=2.2 Treg=0.5 8N=0.3 8EM=3.8 MAIT=3.2 gdT=3.4 NKd=3.0 NKb=2.4
GZMA   0.05 | 4CM=0.15 4EM=1.0 8EM=2.2 MAIT=2.0 gdT=2.2 NKd=2.6 NKb=2.4
GZMH   0.02 | 8EM=2.0 gdT=1.4 NKd=1.6 4EM=0.3 NKb=0.3 MAIT=0.4
GZMB   0.02 | NKd=2.8 NKb=1.5 pDC=2.0 8EM=1.2 gdT=1.2 4EM=0.1 MAIT=0.2
NKG7   0.1  | NKd=3.5 NKb=3.4 8EM=3.0 gdT=3.0 MAIT=2.4 4EM=0.8 4CM=0.15 8N=0.2 M16=0.4 pDC=0.3
GNLY   0.1  | NKd=3.9 NKb=3.6 8EM=2.4 gdT=2.8 MAIT=1.0 4EM=0.4
PRF1   0.03 | NKd=2.5 NKb=1.9 8EM=1.6 gdT=1.8 MAIT=0.6 4EM=0.25
CST7   0.05 | NKd=2.0 NKb=1.8 8EM=1.8 gdT=1.8 MAIT=1.4 4EM=0.6
FGFBP2 0.02 | NKd=2.0 8EM=1.4 gdT=1.2 NKb=0.1 4EM=0.1
GZMM   0.05 | NKd=1.0 NKb=1.2 8EM=1.4 gdT=1.2 MAIT=1.0 4EM=0.8 4CM=0.3
CTSW   0.05 | NKd=1.8 NKb=1.8 8EM=1.6 gdT=1.6 MAIT=1.4 4EM=0.6
# ---------------- NK ----------------
KLRD1  0.03 | NK=2.5 8EM=1.3 gdT=2.0 MAIT=1.2 4EM=0.2
KLRF1  0.02 | NKd=1.8 NKb=1.8 gdT=0.4 8EM=0.2
SH2D1B 0.01 | NKd=1.2 NKb=0.6 8EM=0.1
NCR1   0.01 | NK=0.6
IL2RB  0.05 | NKd=1.6 NKb=1.5 8EM=1.0 gdT=1.0 MAIT=0.6
TYROBP 0.15 | NKd=2.8 NKb=2.8 M14=3.2 M16=3.4 DC2=3.0 pDC=1.0 8EM=0.6 gdT=0.8 MAIT=0.2
FCER1G 0.1  | NKd=2.4 NKb=2.4 M14=2.8 M16=3.2 DC2=2.4 pDC=1.0 gdT=0.6 8EM=0.3
FCGR3A 0.03 | NKd=2.4 NKb=0.4 M16=3.0 M14=0.4 8EM=0.4 gdT=0.6 DC2=0.1
SPON2  0.03 | NKd=1.8 NKb=0.6 8EM=0.8 gdT=0.8
CX3CR1 0.02 | NKd=0.8 8EM=0.8 M16=1.0 M14=0.3 gdT=0.6
XCL1   0.02 | NKb=2.0 NKd=0.3 gdT=0.2
XCL2   0.02 | NKb=2.0 NKd=0.4
SPINK2 0.01 | NKb=1.2
KLRC1  0.02 | NKb=2.0 NKd=0.8 gdT=0.6 8EM=0.2
NCAM1  0.01 | NKb=0.8 NKd=0.3
# ---------------- Treg ----------------
FOXP3  0.02 | Treg=1.0 4CM=0.05
IL2RA  0.02 | Treg=0.8 4CM=0.2
CTLA4  0.02 | Treg=1.0 4CM=0.3 4EM=0.1
RTKN2  0.01 | Treg=0.6
TIGIT  0.03 | Treg=1.0 4CM=0.2 4EM=0.3 8EM=0.5 gdT=0.3
IKZF2  0.03 | Treg=0.6 gdT=0.3 NK=0.3
FCRL3  0.02 | Treg=0.5 NK=0.3 B=0.3
BATF   0.05 | Treg=0.8 4CM=0.5 4EM=0.4
# ---------------- MAIT ----------------
SLC4A10 0.01 | MAIT=1.0 w=2
NCR3   0.03 | MAIT=0.6 NK=0.2
ZBTB16 0.02 | MAIT=0.6 gdT=0.2 NKb=0.2
TRAV1-2 0.01 | MAIT=1.5 w=2
CXCR6  0.02 | MAIT=0.8 4EM=0.3
RORC   0.01 | MAIT=0.4 4EM=0.1
ME1    0.01 | MAIT=0.3
DPP4   0.03 | MAIT=0.6 4CM=0.4 4EM=0.4
# ---------------- gamma delta ----------------
TRDC   0.03 | AB=0.05 gdT=2.5 NK=1.3 8EM=0.3 MAIT=0.2
TRGC1  0.02 | gdT=1.5 8EM=0.3 NK=0.1 w=2
TRGC2  0.03 | gdT=1.5 8EM=0.6 NK=0.2 8N=0.2
TRDV2  0.01 | gdT=1.2 w=2
TRGV9  0.01 | gdT=1.2 w=2
# ---------------- naive T ----------------
NELL2  0.02 | 8N=1.0 8EM=0.4 4N=0.2 w=2
LINC02446 0.01 | 8N=0.6 w=2
TSHZ2  0.01 | 4N=0.4 4CM=0.2 Treg=0.2
S100B  0.01 | 8N=0.4
FHIT   0.03 | 4N=0.4 8N=0.4 4CM=0.2
PIK3IP1 0.1 | 4N=1.0 8N=1.0 4CM=0.7 Treg=0.5 4EM=0.4 8EM=0.3
NOSIP  0.1  | 4N=0.8 8N=0.8 4CM=0.5 Treg=0.4
LRRN3  0.01 | 4N=0.5 8N=0.5 4CM=0.1
MAL    0.05 | 4N=1.0 4CM=0.8 Treg=0.6 8N=0.4 4EM=0.4
# ---------------- B cells ----------------
MS4A1  0.03 | Bn=2.2 Bm=2.4
CD79A  0.05 | Bn=2.4 Bm=2.6 pDC=0.2
CD79B  0.05 | B=2.0 pDC=0.3
CD19   0.01 | B=0.6
BANK1  0.02 | Bn=1.3 Bm=1.5
CD22   0.01 | B=0.8
PAX5   0.01 | B=0.8
VPREB3 0.01 | Bn=1.0 Bm=0.6
FCRLA  0.01 | B=0.8
TCL1A  0.02 | Bn=2.0 Bm=0.5 pDC=0.4
IGHD   0.02 | Bn=1.6 Bm=0.6
IL4R   0.05 | Bn=1.0 Bm=0.4
FCER2  0.01 | Bn=0.8 Bm=0.2
YBX3   0.05 | Bn=0.6 Bm=0.3
PLPP5  0.01 | Bn=0.4 Bm=0.1
IGHM   0.05 | Bn=2.6 Bm=2.0 pDC=0.2
CD27   0.05 | Bm=0.6 4N=0.6 4CM=0.8 Treg=0.8 8N=0.6 4EM=0.6 MAIT=0.6
TNFRSF13B 0.01 | Bm=0.7 Bn=0.1
AIM2   0.02 | Bm=0.5 Bn=0.1
SSPN   0.01 | Bm=0.4 Bn=0.05
COCH   0.01 | Bm=0.3
IGHA1  0.05 | Bm=1.0 Bn=0.1
IGHG1  0.05 | Bm=0.6
IGHG2  0.02 | Bm=0.3
IGHG3  0.02 | Bm=0.3
CRIP1  0.1  | Bm=1.2 Bn=0.4 4CM=0.6 4EM=0.9 8EM=1.0 MAIT=1.0 gdT=1.0 NK=0.8 M16=0.5
FCRL5  0.01 | Bm=0.4
# ---------------- MHC-II / myeloid ----------------
HLA-DRA 0.1 | B=3.0 M14=3.0 M16=3.4 DC2=4.0 pDC=3.0 8EM=0.3
CD74   1.0  | B=4.0 M14=3.6 M16=4.0 DC2=4.5 pDC=4.0 w=0.5
LYZ    0.3  | M14=4.8 M16=3.4 DC2=4.5 pDC=1.0 B=0.5 w=0.5
S100A8 0.2  | M14=4.0 M16=1.6 DC2=2.5 w=0.5
S100A9 0.4  | M14=4.6 M16=2.4 DC2=3.0 w=0.5
S100A12 0.05 | M14=2.0 M16=0.2 DC2=0.5
VCAN   0.02 | M14=2.0 M16=0.4 DC2=0.6
FCN1   0.03 | M14=2.8 M16=2.0 DC2=0.8
CD14   0.02 | M14=1.6 M16=0.4 DC2=0.4
CST3   0.1  | M14=3.4 M16=3.4 DC2=3.8 pDC=1.6
CTSS   0.2  | M14=2.6 M16=2.8 DC2=2.4 pDC=0.8 NK=0.4
AIF1   0.1  | M14=2.6 M16=3.0 DC2=2.4 pDC=1.0
CSF3R  0.02 | M14=1.2 M16=0.6
MNDA   0.02 | M14=2.0 M16=1.6 DC2=0.6
MS4A7  0.02 | M16=2.0 M14=0.6
CDKN1C 0.02 | M16=1.8 M14=0.1
HES4   0.01 | M16=1.0 M14=0.05
RHOC   0.05 | M16=1.6 M14=0.3 NKd=0.6
LST1   0.1  | M14=2.0 M16=3.0 DC2=1.6
CSF1R  0.02 | M16=1.2 M14=0.3
LYPD2  0.01 | M16=0.6
C1QA   0.01 | M16=0.5
MS4A6A 0.02 | M14=1.2 M16=0.6 DC2=0.6
CD68   0.05 | M14=1.6 M16=2.0 DC2=1.2 pDC=0.3
# ---------------- cDC2 ----------------
FCER1A 0.02 | DC2=2.0 M14=0.2 w=2
CD1C   0.01 | DC2=1.6 Bm=0.1 w=2
CLEC10A 0.01 | DC2=1.6 M14=0.2 w=2
HLA-DQA1 0.05 | DC2=2.2 B=1.4 M14=0.8 M16=0.8 pDC=1.0 w=1.5
HLA-DQB1 0.05 | DC2=2.2 B=1.4 M14=0.8 M16=0.8 pDC=1.0
ENHO   0.01 | DC2=0.8
PKIB   0.01 | DC2=0.6
CD1E   0.01 | DC2=0.4
# ---------------- pDC ----------------
LILRA4 0.01 | pDC=2.2
CLEC4C 0.01 | pDC=0.8
IL3RA  0.02 | pDC=1.2
SERPINF1 0.01 | pDC=1.6
PLD4   0.02 | pDC=2.6 DC2=0.8
TCF4   0.05 | pDC=2.2 B=0.6 DC2=0.4 M16=0.3
IRF7   0.4  | pDC=2.2
ITM2C  0.1  | pDC=2.8 B=0.4
PTCRA  0.01 | pDC=0.8
SCT    0.01 | pDC=0.8
LAMP5  0.01 | pDC=0.8
SMPD3  0.01 | pDC=0.8
TPM2   0.02 | pDC=1.2
JCHAIN 0.02 | pDC=1.4
MZB1   0.02 | pDC=1.8 B=0.2
SPIB   0.02 | pDC=1.6 Bn=0.8 Bm=0.8
IRF8   0.05 | pDC=2.0 DC2=1.4 B=1.0 M14=0.6 M16=0.8
"""

# hand-set per-class bias offsets (added to the LDA constant term)
BIAS = {"NKb": -12.0, "DC2": 2.0, "4N": 1.0, "4EM": -1.0, "Treg": 2.5, "Bm": 2.0}

# Optional hidden-layer "gates": (gene weights, threshold, {class: output weight}).
# A gamma-delta gate (TRDC+TRGC1+CD3) was tried on dev and removed: it did not rescue the
# naive-looking gdT cells and pulled NK cells (which also transcribe TRDC) into gdT.
GATES = []


def parse_table():
    rows = []
    for line in TABLE.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        left, right = line.split("|")
        gene, default = left.split()
        mu = {c: float(default) for c in CLS}
        imp = 1.0
        for tok in right.split():
            k, v = tok.split("=")
            if k == "w":
                imp = float(v)
                continue
            targets = GROUPS.get(k, [k])
            for t in targets:
                assert t in CLS, (gene, t)
                mu[t] = float(v)
        rows.append((gene, np.array([mu[c] for c in CLS]), imp))
    return rows


def gene_var(mu):
    # within-class variance of a log-normalised marker: large for dropout-heavy mid-level genes,
    # smaller for very low or very high (always detected) genes
    m = float(mu.max())
    return 0.35 + 0.35 * min(m, 1.5) / 1.5


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    C, G = len(classes), len(features)
    assert C == len(CLS)
    W0 = np.zeros((C, G), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    for gene, mu, imp in parse_table():
        if gene not in idx:
            continue
        v = gene_var(mu) / imp
        W0[:, idx[gene]] += mu / v
        b -= mu ** 2 / (2 * v)
    for k, val in BIAS.items():
        b[CLS.index(k)] += val
    out = {"W0": W0.astype(np.float32), "b": b.astype(np.float32)}
    if GATES:
        H = len(GATES)
        W1 = np.zeros((H, G), dtype=np.float32)
        b1 = np.zeros(H, dtype=np.float32)
        W2 = np.zeros((C, H), dtype=np.float32)
        for h, (gw, thr, outs) in enumerate(GATES):
            for g, v in gw.items():
                if g in idx:
                    W1[h, idx[g]] = v
            b1[h] = -thr
            for k, v in outs.items():
                W2[CLS.index(k), h] = v
        out.update({"W1": W1, "b1": b1, "W2": W2})
    return out
