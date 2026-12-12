"""Hand-written classifier for 16 PBMC populations.

The model is a Gaussian linear discriminant built from a hand-written table of expected
expression levels: for each marker gene and each class, the mean of x = ln(1 + 1e4*count/total)
that I expect from prior knowledge of PBMC single-cell data (Azimuth / Hao et al. markers,
classical immunology). Nothing is fitted to data.

  logit_c(x) = sum_g mu[c,g] * x_g / s2_g  -  sum_g mu[c,g]^2 / (2 s2_g)  +  alpha * log prior_c

with s2_g a per-gene within-class variance derived from the profile by a fixed rule
(zero-inflated count noise: var(mu) = floor + 1.1 * mu * exp(-mu/2)).
"""
import numpy as np

CLASS_KEYS = ["Bn", "Bm", "M14", "M16", "NKd", "NKb", "cDC", "pDC",
              "4N", "4CM", "4EM", "Treg", "8N", "8EM", "MAIT", "gdT"]
GROUPS = {
    "B": ["Bn", "Bm"], "MONO": ["M14", "M16"], "NK": ["NKd", "NKb"], "DC": ["cDC", "pDC"],
    "MY": ["M14", "M16", "cDC"],
    "T": ["4N", "4CM", "4EM", "Treg", "8N", "8EM", "MAIT", "gdT"],
    "CD4": ["4N", "4CM", "4EM", "Treg"], "CD8": ["8N", "8EM"],
}

# Expected mean log-normalised expression per class.  "d" = default for unlisted classes,
# group keys are applied next, single classes last.
PROFILE = """
# ---------------- T-cell lineage ----------------
CD3E   d=.08 NK=.25 T=1.6 4EM=1.7 8EM=1.7 MAIT=1.7
CD3D   d=.08 NK=.2 T=1.6 4CM=1.7 4EM=1.7 8EM=1.8 MAIT=1.8
CD3G   d=.03 NK=.1 T=1.0 8EM=1.2 MAIT=1.2 gdT=1.1
TRAC   d=.06 NK=.1 T=1.5 4CM=1.6 4EM=1.6 8EM=1.6 MAIT=1.6 gdT=.35
TRBC2  d=.08 NK=.2 T=1.5 4CM=1.6 4EM=1.6 8EM=1.6 MAIT=1.6 gdT=.4
TRBC1  d=.03 NK=.05 T=.9 4CM=1.0 4EM=1.0 8EM=1.0 MAIT=1.0 gdT=.2
CD2    d=.05 NK=1.1 T=1.3 4N=1.0 8N=1.1
CD7    d=.1 pDC=.4 NKd=2.0 NKb=2.2 4N=.9 4CM=1.0 4EM=1.3 Treg=.8 8N=1.4 8EM=1.8 MAIT=1.6 gdT=2.2
CD247  d=.05 NK=1.5 T=1.0 8EM=1.3 gdT=1.3
LCK    d=.05 NK=1.0 T=1.4 4N=1.3
BCL11B d=.03 NK=.1 T=1.1
CD5    d=.05 B=.1 T=.9 8EM=.6 gdT=.3 MAIT=.7
CD6    d=.05 T=1.0 8EM=.8 gdT=.6
CD28   d=.03 CD4=1.0 4EM=.8 8N=.9 8EM=.4 MAIT=1.0 gdT=.3
TRDC   d=.02 pDC=.05 NKd=1.0 NKb=1.2 T=.1 8N=.15 8EM=.3 MAIT=.2 gdT=2.0
TRGC1  d=.02 NK=.1 T=.05 8EM=.1 gdT=1.0
TRGC2  d=.03 NK=.3 T=.08 8EM=.4 MAIT=.2 gdT=1.3
TRDV2  d=.01 T=.02 gdT=1.2
TRGV9  d=.01 T=.02 gdT=1.2
TRDV1  d=.01 T=.02 gdT=.3
TRAV1-2 d=.01 T=.03 MAIT=.6
SLC4A10 d=.01 4EM=.05 8EM=.05 MAIT=1.0
PRSS35 d=.01 MAIT=.5
RBM24  d=.01 MAIT=.4
ZBTB16 d=.02 NK=.2 gdT=.3 MAIT=1.0
CCR6   d=.05 Bn=.6 Bm=.7 4CM=.3 4EM=.4 Treg=.2 MAIT=1.0 gdT=.2
RORC   d=.01 4CM=.1 4EM=.2 MAIT=.5
IL18RAP d=.05 NK=.6 8EM=.3 gdT=.4 MAIT=.8
DPP4   d=.05 4N=.4 4CM=.6 4EM=.5 Treg=.3 8N=.15 8EM=.1 MAIT=.8
NCR3   d=.05 NK=.5 8EM=.3 gdT=.3 MAIT=.9
CXCR6  d=.02 4EM=.3 8EM=.3 gdT=.2 MAIT=.8
KLRB1  d=.03 M14=.05 M16=.05 cDC=.1 NKd=.8 NKb=1.0 4N=.1 4CM=.6 4EM=1.3 Treg=.3 8N=.05 8EM=.8 MAIT=3.0 gdT=1.5
CD8A   d=.03 NKd=.3 NKb=.1 CD4=.05 8N=1.4 8EM=1.6 MAIT=1.2 gdT=.5
CD8B   d=.03 CD4=.05 8N=1.6 8EM=1.4 MAIT=.6 gdT=.2
CD4    d=.02 M14=.6 M16=.7 cDC=.6 pDC=.5 CD4=.9 4EM=.8 CD8=.05 MAIT=.1 gdT=.05
CD40LG d=.02 4N=.5 4CM=.7 4EM=.7 Treg=.4 CD8=.05 MAIT=.1
IL7R   d=.05 M14=.1 M16=.1 cDC=.1 NKd=.1 NKb=.6 4N=1.5 4CM=1.9 4EM=1.9 Treg=.7 8N=1.0 8EM=.8 MAIT=2.2 gdT=1.2
CCR7   d=.02 Bn=.9 Bm=.7 cDC=.2 pDC=.2 NKd=.05 NKb=.3 4N=1.5 4CM=1.0 4EM=.3 Treg=.9 8N=1.4 8EM=.15 MAIT=.2 gdT=.15
LEF1   d=.03 B=.2 NK=.1 4N=1.3 4CM=.8 4EM=.3 Treg=.6 8N=1.4 8EM=.2 MAIT=.3 gdT=.3
TCF7   d=.03 B=.1 NKd=.1 NKb=.4 4N=1.3 4CM=1.1 4EM=.7 Treg=.8 8N=1.3 8EM=.4 MAIT=.8 gdT=.6
SELL   d=.1 Bn=1.3 Bm=1.0 M14=.8 M16=.2 NKd=.3 NKb=1.2 cDC=.5 pDC=.7 4N=1.2 4CM=.9 4EM=.3 Treg=.9 8N=1.3 8EM=.2 MAIT=.3 gdT=.3
MAL    d=.03 4N=1.0 4CM=.9 4EM=.4 Treg=.7 8N=.8 8EM=.2 MAIT=.2 gdT=.2
FHIT   d=.05 4N=.6 4CM=.3 4EM=.1 Treg=.3 8N=.5 8EM=.1 MAIT=.1 gdT=.1
LRRN3  d=.02 4N=.6 4CM=.15 4EM=.05 Treg=.1 8N=.6 8EM=.05
PIK3IP1 d=.3 B=.5 4N=1.2 4CM=.9 4EM=.5 Treg=.6 8N=1.2 8EM=.5 MAIT=.6 gdT=.6
NOSIP  d=.4 4N=1.0 4CM=.8 Treg=.7 8N=1.0
LDHB   d=.7 B=1.4 NK=.8 4N=1.8 4CM=1.8 4EM=1.3 Treg=1.5 8N=1.8 8EM=1.0 MAIT=1.3 gdT=1.2
ITGB1  d=.3 MONO=.6 NKd=.5 4N=.3 4CM=1.0 4EM=1.2 Treg=1.0 8N=.2 8EM=.9 MAIT=1.0 gdT=.8
AQP3   d=.05 4N=.4 4CM=1.0 4EM=1.0 Treg=.5 8N=.3 8EM=.4 MAIT=.8 gdT=.5
ANXA1  d=.1 M14=1.5 M16=1.0 cDC=.8 NK=1.2 4N=.5 4CM=1.3 4EM=2.0 Treg=1.0 8N=.4 8EM=1.6 MAIT=2.3 gdT=1.6
S100A4 d=.4 Bm=.7 M14=3.0 M16=3.5 cDC=2.0 pDC=.5 NK=2.0 4N=.5 4CM=1.5 4EM=2.3 Treg=1.6 8N=.4 8EM=2.3 MAIT=2.4 gdT=2.0
VIM    d=1.5 M14=2.8 M16=2.8 cDC=2.5 NK=1.8 4N=1.5 4CM=2.2 4EM=2.5 Treg=2.3 8N=1.4 8EM=2.3 MAIT=2.5 gdT=2.3
IL32   d=.1 NKd=1.0 NKb=1.8 4N=1.0 4CM=2.0 4EM=2.6 Treg=2.2 8N=.9 8EM=2.6 MAIT=2.4 gdT=2.3
LTB    d=.3 B=1.8 M14=.2 M16=.4 pDC=.8 NKb=.8 4N=2.3 4CM=2.6 4EM=2.0 Treg=2.4 8N=2.0 8EM=.8 MAIT=1.8 gdT=1.2
SOX4   d=.05 pDC=.5 4N=.4 8N=.5
# ---------------- cytotoxic program ----------------
GZMK   d=.02 4CM=.1 4EM=1.3 Treg=.05 8N=.05 8EM=1.7 MAIT=2.3 gdT=.7 NKd=.3 NKb=2.0
GZMA   d=.03 4CM=.1 4EM=.8 8EM=2.0 MAIT=1.5 gdT=2.0 NKd=2.3 NKb=1.8
GZMH   d=.02 4EM=.4 8EM=1.8 MAIT=.2 gdT=1.6 NKd=1.0 NKb=.1
GZMB   d=.02 pDC=2.0 NKd=2.5 NKb=.7 4EM=.1 8EM=.8 gdT=.9
GNLY   d=.05 NKd=4.0 NKb=3.0 4CM=.1 4EM=.5 8EM=2.2 MAIT=1.0 gdT=2.8
NKG7   d=.1 M16=.3 pDC=.3 NKd=3.5 NKb=2.8 4N=.1 4CM=.3 4EM=1.2 Treg=.2 8N=.2 8EM=2.8 MAIT=2.3 gdT=2.8
CST7   d=.05 NKd=1.8 NKb=1.6 4EM=.6 8EM=1.6 MAIT=1.2 gdT=1.5
PRF1   d=.03 NKd=2.2 NKb=1.3 4EM=.3 8EM=1.3 MAIT=.6 gdT=1.6
CCL5   d=.1 pDC=.05 NKd=2.5 NKb=1.8 4N=.1 4CM=.6 4EM=2.5 Treg=.5 8N=.3 8EM=3.8 MAIT=3.2 gdT=3.3
CCL4   d=.1 M14=.3 M16=.3 NKd=1.8 NKb=1.5 4EM=.5 8EM=1.6 MAIT=1.0 gdT=1.3
KLRD1  d=.03 NKd=2.5 NKb=2.5 4EM=.2 8EM=1.2 MAIT=.9 gdT=1.8
KLRF1  d=.01 NKd=1.8 NKb=1.6 8EM=.15 gdT=.3
FGFBP2 d=.01 NKd=2.0 NKb=.1 4EM=.3 8EM=1.2 MAIT=.05 gdT=1.3
SPON2  d=.05 NKd=1.8 NKb=.5 8EM=.8 gdT=.9
FCGR3A d=.05 M14=.3 M16=3.2 NKd=2.5 NKb=.5 8EM=.5 gdT=.6
NCAM1  d=.02 NKd=.3 NKb=1.3 8EM=.1 gdT=.1
XCL2   d=.05 NKd=.6 NKb=1.9 gdT=.2
XCL1   d=.03 NKd=.3 NKb=1.3 gdT=.2
SPINK2 d=.01 NKd=.05 NKb=1.0
KLRC1  d=.02 NKd=.9 NKb=1.7 8EM=.3 gdT=.7
KIT    d=.01 NKb=.4
SH2D1B d=.01 NKd=1.0 NKb=.8 8EM=.1 gdT=.2
CX3CR1 d=.02 M14=.2 M16=1.2 NKd=.7 8EM=.4 gdT=.4
CD160  d=.02 NKd=.5 NKb=.3 8EM=.4 MAIT=.2 gdT=.6
ZNF683 d=.02 NKd=.3 8EM=.6 MAIT=.1 gdT=.7
KLRG1  d=.05 NKd=.7 NKb=.2 4EM=.6 8EM=1.0 MAIT=1.0 gdT=1.0
TYROBP d=.1 M14=3.0 M16=3.3 cDC=2.5 pDC=.8 NKd=3.0 NKb=2.8 8EM=.3 gdT=.6
FCER1G d=.05 M14=2.5 M16=3.0 cDC=2.0 pDC=1.5 NKd=2.0 NKb=2.0 8EM=.2 gdT=.4
# ---------------- Treg ----------------
FOXP3  d=.01 4CM=.05 Treg=.7
RTKN2  d=.01 4CM=.05 Treg=.6
IL2RA  d=.02 4N=.05 4CM=.25 4EM=.1 Treg=.7
CTLA4  d=.02 4N=.1 4CM=.25 4EM=.2 Treg=.8
TIGIT  d=.03 NK=.2 4N=.05 4CM=.3 4EM=.5 Treg=1.3 8N=.05 8EM=.7 MAIT=.4 gdT=.5
IKZF2  d=.05 NK=.3 8EM=.2 gdT=.3 Treg=1.0
FCRL3  d=.05 B=.3 NKd=.4 8EM=.2 gdT=.3 Treg=.8
LAIR2  d=.01 4CM=.05 Treg=.4
AC133644.2 d=.02 Treg=.4
# ---------------- CD8 naive ----------------
S100B  d=.02 8N=.9 8EM=.1
LINC02446 d=.02 8N=1.0 8EM=.3 MAIT=.1
CRTAM  d=.02 8N=.5 8EM=.4
RGS10  d=.4 8N=1.2 4N=.7 4CM=.5
CD27   d=.1 Bn=.1 Bm=.6 4N=1.0 4CM=1.2 4EM=.7 Treg=1.1 8N=1.0 8EM=.5 MAIT=.9 gdT=.5
# ---------------- B lineage ----------------
MS4A1  d=.03 pDC=.05 Bn=2.5 Bm=2.7
CD79A  d=.03 pDC=.5 Bn=3.0 Bm=3.0
CD79B  d=.05 pDC=.5 Bn=2.5 Bm=2.5
BANK1  d=.02 Bn=1.5 Bm=1.8
CD19   d=.01 B=.8
CD22   d=.01 Bn=1.0 Bm=.9
PAX5   d=.01 Bn=.8 Bm=.9
VPREB3 d=.01 Bn=1.0 Bm=.6
FCRLA  d=.01 Bn=.8 Bm=1.0
IGHM   d=.05 pDC=.2 Bn=3.0 Bm=2.0
IGHD   d=.01 Bn=2.0 Bm=.7
TCL1A  d=.02 pDC=.7 Bn=2.3 Bm=.6
IL4R   d=.1 T=.2 Bn=1.2 Bm=.5
FCER2  d=.01 Bn=1.0 Bm=.3
YBX3   d=.15 Bn=.8 Bm=.4
PLPP5  d=.01 Bn=.5 Bm=.15
AIM2   d=.02 Bn=.1 Bm=.8
TNFRSF13B d=.01 Bn=.05 Bm=.8
SSPN   d=.01 Bn=.05 Bm=.5
COCH   d=.01 Bn=.02 Bm=.4
LINC01857 d=.01 Bn=.2 Bm=.7
TEX9   d=.01 Bn=.05 Bm=.3
RALGPS2 d=.05 Bn=.6 Bm=.8
IGHA1  d=.05 Bn=.1 Bm=1.2
IGHG1  d=.03 Bn=.05 Bm=.6
IGHG2  d=.01 Bm=.3
IGHA2  d=.01 Bm=.2
IGHG3  d=.01 Bm=.2
CRIP1  d=.3 Bn=.5 Bm=1.5 M14=.5 M16=1.0 cDC=.8 pDC=.5 NK=1.5 4N=.5 4CM=1.3 4EM=1.8 Treg=1.3 8N=.5 8EM=2.0 MAIT=2.0 gdT=2.0
HLA-DRA d=.1 NK=.2 4EM=.2 8EM=.2 Bn=3.5 Bm=3.7 M14=3.5 M16=4.0 cDC=4.8 pDC=3.5
HLA-DQA1 d=.05 B=1.5 MONO=1.2 cDC=2.5 pDC=1.5
# ---------------- monocytes ----------------
LYZ    d=.6 M14=5.0 M16=3.8 cDC=4.5 pDC=1.0
S100A9 d=.5 M14=5.0 M16=3.0 cDC=3.0 pDC=.5
S100A8 d=.3 M14=4.5 M16=2.0 cDC=2.0 pDC=.3
S100A12 d=.05 M14=2.0 M16=.3 cDC=.3
CD14   d=.02 M14=1.8 M16=.5 cDC=.3
VCAN   d=.02 M14=2.3 M16=.4 cDC=.8
FCN1   d=.05 M14=3.0 M16=2.2 cDC=.7
CSF3R  d=.05 M14=1.5 M16=.8
MNDA   d=.05 B=.3 M14=2.0 M16=1.5 cDC=.7 pDC=.1
CST3   d=.1 M14=3.5 M16=3.8 cDC=4.2 pDC=2.5
CTSS   d=.2 M14=3.0 M16=3.3 cDC=2.8 pDC=1.0 NK=.5
LST1   d=.1 M14=2.3 M16=3.3 cDC=1.5 pDC=.3
AIF1   d=.2 M14=3.0 M16=3.5 cDC=2.8 pDC=1.0
MS4A7  d=.02 M14=.7 M16=2.5 cDC=.2
CDKN1C d=.02 M14=.2 M16=2.3
HES4   d=.02 M14=.1 M16=1.3
RHOC   d=.1 M14=.2 M16=1.5 NKd=.5
SMIM25 d=.01 M14=.1 M16=1.3
LYPD2  d=.01 M14=.05 M16=.8
TCF7L2 d=.05 M14=.2 M16=1.0
CSF1R  d=.02 M14=.6 M16=1.5 cDC=.5
# ---------------- dendritic cells ----------------
FCER1A d=.03 M14=.1 cDC=2.5
CD1C   d=.01 B=.2 cDC=1.8
CLEC10A d=.01 M14=.1 cDC=1.5
ENHO   d=.05 cDC=1.0
LILRA4 d=.01 pDC=2.2
IL3RA  d=.02 cDC=.2 pDC=1.2
SERPINF1 d=.02 pDC=1.6
CLEC4C d=.01 pDC=.6
ITM2C  d=.1 Bm=.5 cDC=.5 pDC=2.5
PLD4   d=.02 M16=.3 cDC=1.0 pDC=2.5
TCF4   d=.1 B=1.0 M16=.2 pDC=2.5
IRF8   d=.05 B=1.2 MONO=.8 cDC=1.5 pDC=2.5
JCHAIN d=.02 pDC=1.5
MZB1   d=.03 Bm=.3 pDC=1.8
PTCRA  d=.01 pDC=1.0
LAMP5  d=.01 pDC=.9
SPIB   d=.02 B=.5 pDC=1.5
"""

# Class frequencies of the test set given in TASK.md (used, damped, as a prior).
COUNTS = [471, 598, 3637, 407, 1434, 58, 217, 93, 1352, 805, 327, 115, 682, 1333, 104, 366]


def parse_profile():
    genes, rows = [], []
    for line in PROFILE.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        g, kv = parts[0], dict(p.split("=") for p in parts[1:])
        row = {}
        d = float(kv.pop("d"))
        for k in CLASS_KEYS:
            row[k] = d
        for k, v in kv.items():  # groups first
            if k in GROUPS:
                for c in GROUPS[k]:
                    row[c] = float(v)
        for k, v in kv.items():
            if k not in GROUPS:
                assert k in CLASS_KEYS, (g, k)
                row[k] = float(v)
        genes.append(g)
        rows.append([row[k] for k in CLASS_KEYS])
    return genes, np.array(rows).T  # (16, G)


def var_rule(mu, floor=0.15):
    return floor + 1.1 * mu * np.exp(-mu / 2.0)


def make_linear(mu, alpha=0.5, floor=0.15, mix=0.5):
    v = var_rule(mu, floor)                       # (16, G) per-class variance
    s2 = (1 - mix) * v.mean(0) + mix * v.max(0)   # shared per-gene variance
    W = mu / s2
    b = -(mu ** 2 / (2 * s2)).sum(1)
    prior = np.array(COUNTS, float)
    prior /= prior.sum()
    b = b + alpha * np.log(prior)
    return W, b


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    genes, mu = parse_profile()
    assert len(genes) == len(set(genes)), "duplicate gene in profile"
    keep = [i for i, g in enumerate(genes) if g in idx]
    W_small, b = make_linear(mu[:, keep])
    W0 = np.zeros((len(classes), len(features)))
    for j, gi in enumerate(keep):
        W0[:, idx[genes[gi]]] = W_small[:, j]
    return {"W0": W0, "b": b}
