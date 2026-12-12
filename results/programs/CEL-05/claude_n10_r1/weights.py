"""Hand-written classifier for 16 PBMC populations -- no training, no data.

Model: a diagonal, shared-variance Gaussian classifier (nearest-centroid / LDA form) whose class centroids
are written by hand. For every marker gene g I wrote down my estimate of its mean expression
mu[c, g] (in the task's units, ln(1 + CP10k), averaged over all cells of class c including the zeros),
from published marker knowledge (Hao et al. 2021 / Azimuth marker lists, classic immunology).
A per-gene variance v[g] is set by a fixed rule from the table (v = V0 + V1 * max_c mu[c, g]).

    log p(x | c) = -sum_g (x_g - mu_cg)^2 / (2 v_g) + const
    =>  logit_c  =  sum_g (mu_cg / v_g) x_g  -  sum_g mu_cg^2 / (2 v_g)  +  bias_c

which is exactly linear: W0[c, g] = mu_cg / v_g,  b[c] = -sum_g mu_cg^2 / (2 v_g) + bias_c.
"""
import numpy as np

CLS = ["Bn", "Bm", "M14", "M16", "NKd", "NKb", "DC2", "pDC",
       "T4N", "T4CM", "T4EM", "Treg", "T8N", "T8EM", "MAIT", "gdT"]
FULL = ["B_naive", "B_memory", "CD14_monocyte", "CD16_monocyte", "NK_CD56dim", "NK_CD56bright",
        "cDC2", "pDC", "CD4_naive_T", "CD4_TCM", "CD4_TEM", "Treg", "CD8_naive_T", "CD8_TEM",
        "MAIT", "gamma_delta_T"]
GROUPS = {
    "B": ["Bn", "Bm"], "MONO": ["M14", "M16"], "NK": ["NKd", "NKb"], "DC": ["DC2", "pDC"],
    "MYE": ["M14", "M16", "DC2"],
    "CD4": ["T4N", "T4CM", "T4EM", "Treg"], "CD8": ["T8N", "T8EM"],
    "T": ["T4N", "T4CM", "T4EM", "Treg", "T8N", "T8EM", "MAIT", "gdT"],
    "TMEM": ["T4CM", "T4EM", "Treg", "T8EM", "MAIT", "gdT"],
    "TEFF": ["T8EM", "MAIT", "gdT"],
}

# Each line: GENE default  key=value ...   (keys: class short names or GROUPS; later keys override)
TABLE = """
# ---------------- T lineage ----------------
CD3E     0.05  B=0.1 NK=0.35 pDC=0.1 T=1.7
CD3D     0.05  B=0.1 NK=0.35 T=1.7 Treg=1.5
CD3G     0.02  NK=0.25 T=1.15
TRAC     0.03  NK=0.1 T=1.45 gdT=0.5
TRBC1    0.03  NK=0.1 T=1.0 gdT=0.4
TRBC2    0.05  NK=0.3 T=1.85 gdT=0.8
CD5      0.02  B=0.1 CD4=0.85 T8N=0.7 T8EM=0.5 MAIT=0.5 gdT=0.2
CD6      0.02  NK=0.05 CD4=0.8 T8N=0.7 T8EM=0.6 MAIT=0.7 gdT=0.4
BCL11B   0.02  NK=0.1 T=0.9 gdT=0.7
CD28     0.02  T4N=0.6 T4CM=0.8 T4EM=0.7 Treg=0.7 T8N=0.5 T8EM=0.3 MAIT=0.7 gdT=0.1
CD2      0.05  NK=1.0 NKb=1.1 T4N=1.0 T4CM=1.3 T4EM=1.4 Treg=1.2 T8N=1.0 T8EM=1.5 MAIT=1.5 gdT=1.4
CD7      0.05  NKd=1.5 NKb=1.8 pDC=0.4 T4N=1.1 T4CM=1.0 T4EM=1.1 Treg=0.8 T8N=1.3 T8EM=1.6 MAIT=1.4 gdT=1.8
LCK      0.05  B=0.1 NK=1.0 NKb=1.2 T=1.4
IL7R     0.08  NKb=0.5 T4N=1.5 T4CM=2.0 T4EM=2.0 Treg=1.0 T8N=1.1 T8EM=0.9 MAIT=2.3 gdT=0.8
LTB      0.3   B=1.5 MONO=0.25 NKd=0.3 NKb=1.0 DC2=0.5 pDC=0.8 T4N=2.5 T4CM=2.8 T4EM=2.3 Treg=2.5 T8N=2.0 T8EM=0.9 MAIT=1.8 gdT=1.0
# ---------------- CD4 / CD8 ----------------
CD4      0.02  MONO=0.75 DC2=0.5 pDC=0.5 T4N=0.7 T4CM=0.8 T4EM=0.8 Treg=0.8 MAIT=0.1 CD8=0.05 gdT=0.05
CD40LG   0.01  T4N=0.4 T4CM=0.7 T4EM=0.7 Treg=0.3 CD8=0.05 MAIT=0.1 gdT=0.05
CD8A     0.02  NKd=0.3 NKb=0.1 CD4=0.05 T8N=1.5 T8EM=1.8 MAIT=1.5 gdT=0.5
CD8B     0.02  NK=0.05 CD4=0.06 T8N=1.6 T8EM=1.5 MAIT=0.7 gdT=0.2
LINC02446 0.01 T8N=0.6 T8EM=0.25 T4N=0.05
# ---------------- naive / memory ----------------
CCR7     0.03  Bn=1.0 Bm=0.8 NKb=0.3 DC2=0.1 pDC=0.2 T4N=1.3 T4CM=1.0 T4EM=0.3 Treg=0.8 T8N=1.3 T8EM=0.1 MAIT=0.2 gdT=0.1
LEF1     0.03  B=0.1 NKb=0.2 T4N=1.2 T4CM=0.8 T4EM=0.3 Treg=0.6 T8N=1.4 T8EM=0.2 MAIT=0.2 gdT=0.3
TCF7     0.03  B=0.1 NKd=0.1 NKb=0.7 T4N=1.3 T4CM=1.2 T4EM=0.8 Treg=0.8 T8N=1.4 T8EM=0.5 MAIT=0.9 gdT=0.7
SELL     0.05  Bn=1.0 Bm=0.6 M14=0.6 M16=0.1 NKd=0.3 NKb=1.2 DC2=0.3 pDC=0.5 T4N=1.1 T4CM=0.8 T4EM=0.3 Treg=0.6 T8N=1.1 T8EM=0.2 MAIT=0.3 gdT=0.3
LRRN3    0.01  T4N=0.5 T4CM=0.12 T8N=0.5 Treg=0.05
FHIT     0.04  T4N=0.5 T4CM=0.3 Treg=0.2 T8N=0.5 T4EM=0.1
NUCB2    0.04  T4N=0.4 T4CM=0.2 Treg=0.2 T8N=0.4
TSHZ2    0.01  T4N=0.3 T4CM=0.15 Treg=0.1
ACTN1    0.03  T4N=0.5 T4CM=0.2 Treg=0.3 T8N=0.4
MAL      0.03  T4N=1.0 T4CM=1.0 T4EM=0.5 Treg=0.7 T8N=0.6 T8EM=0.2 MAIT=0.3 gdT=0.2
S100A4   0.3   B=0.5 Bm=1.0 M14=3.0 M16=3.5 NKd=2.0 NKb=1.5 DC2=2.5 pDC=0.3 T4N=0.7 T4CM=2.2 T4EM=2.8 Treg=2.0 T8N=0.7 T8EM=3.0 MAIT=3.0 gdT=2.8
IL32     0.08  NKd=1.0 NKb=1.2 T4N=1.0 T4CM=2.1 T4EM=2.5 Treg=2.0 T8N=0.9 T8EM=2.6 MAIT=2.6 gdT=2.2
ANXA1    0.2   M14=1.5 M16=1.0 NK=1.0 DC2=0.8 pDC=0.1 T4N=0.5 T4CM=1.4 T4EM=1.8 Treg=1.2 T8N=0.4 T8EM=1.5 MAIT=2.0 gdT=1.5
ICOS     0.01  T4N=0.3 T4CM=0.6 T4EM=0.7 Treg=0.9 T8N=0.05 T8EM=0.1 MAIT=0.3 gdT=0.05
ITGB1    0.2   B=0.3 Bm=0.6 MONO=0.5 NK=0.3 T4N=0.3 T4CM=0.9 T4EM=1.1 Treg=1.0 T8N=0.2 T8EM=0.7 MAIT=0.9 gdT=0.6
AQP3     0.02  T4N=0.4 T4CM=1.0 T4EM=0.9 Treg=0.5 T8N=0.2 T8EM=0.4 MAIT=0.9 gdT=0.3
KLRB1    0.03  NKd=1.0 NKb=1.0 T4CM=0.75 T4EM=1.6 Treg=0.3 T4N=0.05 T8N=0.05 T8EM=0.7 MAIT=3.2 gdT=1.7
DPP4     0.02  T4N=0.3 T4CM=0.5 T4EM=0.5 Treg=0.2 MAIT=1.0 T8N=0.1 T8EM=0.1
# ---------------- cytotoxic / effector ----------------
GZMK     0.01  NKd=0.2 NKb=1.8 T4CM=0.15 T4EM=1.7 Treg=0.05 T8N=0.05 T8EM=1.5 MAIT=2.0 gdT=1.0
CCL5     0.1   M16=0.2 NKd=2.5 NKb=1.5 T4CM=0.4 T4EM=2.5 Treg=0.2 T8N=0.2 T8EM=3.5 MAIT=3.0 gdT=3.0
GZMA     0.03  NKd=2.0 NKb=1.6 T4CM=0.1 T4EM=1.1 T8N=0.1 T8EM=2.0 MAIT=2.0 gdT=2.0
NKG7     0.1   M16=0.3 NKd=3.5 NKb=3.0 pDC=0.3 T4CM=0.3 T4EM=1.7 Treg=0.2 T8N=0.2 T8EM=3.0 MAIT=2.3 gdT=3.0
GNLY     0.1   NKd=4.5 NKb=3.0 T4CM=0.2 T4EM=0.8 T8EM=2.5 MAIT=1.0 gdT=3.0
GZMB     0.03  NKd=3.0 NKb=1.0 pDC=2.5 T4EM=0.2 T8EM=1.3 MAIT=0.2 gdT=1.5
GZMH     0.02  NKd=1.5 NKb=0.3 T4EM=0.3 T8EM=1.9 MAIT=0.4 gdT=1.8
PRF1     0.03  NKd=2.5 NKb=1.6 T4EM=0.3 T8EM=1.5 MAIT=0.6 gdT=2.0
FGFBP2   0.01  NKd=2.2 NKb=0.2 T4EM=0.1 T8EM=1.2 MAIT=0.1 gdT=1.5
CST7     0.03  NKd=1.8 NKb=1.5 T4CM=0.1 T4EM=0.7 T8EM=1.8 MAIT=1.4 gdT=1.8
KLRD1    0.03  NKd=2.2 NKb=2.2 T4EM=0.3 T8EM=1.0 MAIT=1.0 gdT=1.6
CTSW     0.05  NKd=2.0 NKb=2.0 T4CM=0.2 T4EM=0.5 T8N=0.3 T8EM=1.8 MAIT=1.6 gdT=1.8
KLRG1    0.03  NKd=0.8 NKb=0.4 T4CM=0.2 T4EM=0.8 T8EM=1.2 MAIT=1.2 gdT=1.0
CCL4     0.1   M14=0.3 NKd=1.5 NKb=1.0 T4EM=0.3 T8EM=1.3 MAIT=1.0 gdT=1.2
IL2RB    0.03  NK=1.2 T8EM=0.7 gdT=0.8 MAIT=0.5 T4EM=0.2
# ---------------- NK ----------------
KLRF1    0.01  NKd=1.6 NKb=1.6 T8EM=0.1 gdT=0.3
SH2D1B   0.01  NKd=1.0 NKb=0.7 T8EM=0.05 gdT=0.1
NCR1     0.005 NKd=0.5 NKb=0.6 T8EM=0.02 gdT=0.05
NCAM1    0.01  NKd=0.4 NKb=1.5 T8EM=0.05 gdT=0.05
TYROBP   0.1   M14=3.5 M16=3.8 NKd=3.0 NKb=3.0 DC2=3.0 pDC=1.0 T8EM=0.5 gdT=0.8 MAIT=0.2
FCER1G   0.05  M14=3.0 M16=3.5 NKd=2.0 NKb=2.5 DC2=2.5 pDC=1.5 T8EM=0.2 gdT=0.5
FCGR3A   0.03  M14=0.2 M16=3.0 NKd=2.2 NKb=0.4 T8EM=0.4 gdT=0.5
SPON2    0.02  NKd=1.6 NKb=0.6 T8EM=0.6 gdT=0.8
CX3CR1   0.01  M14=0.1 M16=1.0 NKd=0.7 T8EM=0.7 gdT=0.7
MYOM2    0.01  NKd=0.6
KIR2DL1  0.005 NKd=0.3 T8EM=0.08
KIR3DL1  0.005 NKd=0.3 T8EM=0.08
KIR2DL3  0.005 NKd=0.3 T8EM=0.08
XCL1     0.01  NKd=0.3 NKb=1.8 gdT=0.3 T8EM=0.1
XCL2     0.01  NKd=0.3 NKb=1.5 gdT=0.2 T8EM=0.1
SPINK2   0.01  NKb=1.0 NKd=0.05
KLRC1    0.01  NKd=0.7 NKb=1.5 gdT=0.6 T8EM=0.3
# ---------------- gamma-delta / MAIT ----------------
TRDC     0.01  NKd=0.8 NKb=1.0 gdT=2.5 T8EM=0.2
TRGC1    0.01  NK=0.1 gdT=1.2 T8EM=0.1
TRGC2    0.02  NK=0.4 gdT=1.5 T8EM=0.4 MAIT=0.3
TRDV2    0.005 gdT=1.5
TRGV9    0.005 gdT=1.5
SLC4A10  0.005 MAIT=1.2 T8EM=0.05
TRAV1-2  0.01  MAIT=1.3 T8EM=0.05
NCR3     0.02  NK=0.4 MAIT=0.9 gdT=0.3
CXCR6    0.01  MAIT=1.0 T4EM=0.3 T8EM=0.4 gdT=0.3
PRSS35   0.005 MAIT=0.5
RORC     0.005 MAIT=0.4 T4EM=0.1
ZBTB16   0.01  MAIT=0.5 gdT=0.3 NK=0.2
CCR6     0.02  Bn=0.7 Bm=0.8 T4CM=0.3 T4EM=0.4 MAIT=0.7 Treg=0.2
ME1      0.02  MAIT=0.4
# ---------------- Treg ----------------
FOXP3    0.005 Treg=0.6 T4CM=0.04
IL2RA    0.01  Treg=0.6 T4CM=0.15 T4EM=0.08
CTLA4    0.01  Treg=0.6 T4CM=0.15 T4EM=0.15 T4N=0.04
RTKN2    0.01  Treg=0.4
TIGIT    0.02  Treg=0.7 T4CM=0.25 T4EM=0.4 T8EM=0.4 NK=0.1 MAIT=0.3 gdT=0.3
IKZF2    0.02  Treg=0.5 gdT=0.3 T8EM=0.2 NK=0.3
FCRL3    0.02  Treg=0.4 NK=0.3 T8EM=0.15 B=0.15
LAIR2    0.005 Treg=0.3
BATF     0.1   Treg=0.8 T4CM=0.45 T4EM=0.4 T4N=0.2 T8N=0.15 T8EM=0.2
TNFRSF4  0.01  Treg=0.3 T4CM=0.15 T4EM=0.1
DUSP4    0.03  Treg=0.5 T4CM=0.3 T4EM=0.3 T8EM=0.3
# ---------------- CD8 naive ----------------
S100B    0.01  T8N=0.5 T8EM=0.1
NELL2    0.02  T8N=1.0 T4N=0.3 T4CM=0.3 T8EM=0.5 MAIT=0.2
CRTAM    0.01  T8N=0.3 T8EM=0.2
CD27     0.05  Bm=0.6 Bn=0.1 NK=0.1 T4N=1.3 T4CM=1.3 T4EM=0.9 Treg=1.3 T8N=1.3 T8EM=0.7 MAIT=1.0 gdT=0.5
# ---------------- B ----------------
MS4A1    0.03  Bn=2.0 Bm=2.4
CD79A    0.03  B=2.5 pDC=0.1
CD79B    0.05  B=2.0 pDC=0.4
BANK1    0.02  Bn=1.2 Bm=1.3
CD19     0.01  B=0.7
CD22     0.01  B=0.8 Bm=0.7
PAX5     0.01  B=0.7
FCRLA    0.01  B=0.6
VPREB3   0.01  B=0.5 Bm=0.4
BLK      0.01  B=0.5
IGHM     0.2   Bn=3.0 Bm=2.0 pDC=0.3
IGHD     0.05  Bn=2.0 Bm=0.7
TCL1A    0.03  Bn=2.3 Bm=0.5 pDC=1.0
IL4R     0.05  Bn=1.0 Bm=0.4 MONO=0.2
FCER2    0.01  Bn=1.0 Bm=0.3
YBX3     0.05  Bn=0.7 Bm=0.3
PLPP5    0.01  Bn=0.4 Bm=0.1
TNFRSF13B 0.01 Bn=0.1 Bm=0.8
AIM2     0.02  Bn=0.1 Bm=0.7
IGHA1    0.05  Bn=0.1 Bm=1.0
IGHG1    0.05  Bn=0.05 Bm=0.8
IGHA2    0.02  Bn=0.05 Bm=0.3
IGHG2    0.02  Bn=0.05 Bm=0.4
IGHG3    0.02  Bn=0.05 Bm=0.3
SSPN     0.01  Bn=0.05 Bm=0.4
COCH     0.005 Bn=0.02 Bm=0.3
LINC01857 0.01 Bn=0.1 Bm=0.4
LINC01781 0.005 Bn=0.05 Bm=0.3
TEX9     0.005 Bn=0.05 Bm=0.3
RALGPS2  0.02  Bn=0.6 Bm=0.8
CLECL1   0.01  Bn=0.1 Bm=0.3
HLA-DRA  0.2   B=3.0 M14=3.5 M16=3.5 DC2=4.5 pDC=3.5 NK=0.3
# ---------------- myeloid ----------------
LYZ      0.4   M14=5.5 M16=4.0 DC2=5.0 pDC=0.6 B=0.5
S100A9   0.4   M14=5.0 M16=3.5 DC2=3.0
S100A8   0.3   M14=4.5 M16=2.5 DC2=2.2
S100A12  0.05  M14=2.5 M16=0.5 DC2=0.5
VCAN     0.03  M14=2.0 M16=0.3 DC2=0.6
CD14     0.03  M14=1.8 M16=0.4 DC2=0.3
FCN1     0.1   M14=3.0 M16=2.5 DC2=0.7
CSF3R    0.03  M14=1.2 M16=0.5 DC2=0.2
CST3     0.15  M14=3.5 M16=3.5 DC2=4.0 pDC=1.5 B=0.2
AIF1     0.1   M14=3.0 M16=3.5 DC2=3.0 pDC=0.5 NK=0.3
CTSS     0.2   M14=3.0 M16=3.0 DC2=2.5 pDC=1.0 NK=0.5 B=0.5
LST1     0.1   M14=2.2 M16=3.2 DC2=1.8
SPI1     0.05  M14=1.2 M16=1.3 DC2=1.2 pDC=0.6 B=0.3
MNDA     0.05  M14=2.2 M16=1.3 DC2=0.5 B=0.4
CD68     0.05  M14=1.3 M16=1.5 DC2=1.0 pDC=0.5
SERPINA1 0.03  M14=1.8 M16=2.0 DC2=0.8
CSF1R    0.02  M14=0.5 M16=1.5 DC2=0.4
CDKN1C   0.02  M14=0.1 M16=1.8
MS4A7    0.02  M14=0.7 M16=2.2
HES4     0.01  M14=0.05 M16=0.8
RHOC     0.05  M14=0.3 M16=1.3 NK=0.3
C1QA     0.01  M14=0.05 M16=0.5
TCF7L2   0.02  M14=0.2 M16=1.2
SIGLEC10 0.005 M14=0.05 M16=0.6
VMO1     0.005 M14=0.05 M16=0.6
CD36     0.02  M14=1.0 M16=0.4 DC2=0.3
G0S2     0.05  M14=1.0 M16=0.3
# ---------------- cDC2 ----------------
FCER1A   0.01  DC2=2.0 M14=0.1
CD1C     0.01  DC2=1.5 Bn=0.2 Bm=0.3
CLEC10A  0.01  DC2=1.4 M14=0.1
ENHO     0.01  DC2=0.6
PKIB     0.01  DC2=0.5
CD1E     0.005 DC2=0.6
# ---------------- pDC ----------------
LILRA4   0.005 pDC=2.0
CLEC4C   0.005 pDC=0.8
IL3RA    0.01  pDC=1.0 DC2=0.1
SERPINF1 0.01  pDC=1.5
PLD4     0.01  pDC=2.0 DC2=0.6 M16=0.2
ITM2C    0.05  pDC=2.5 Bn=0.4 Bm=0.6 DC2=0.3
TCF4     0.05  pDC=2.2 B=0.8
IRF7     0.3   pDC=2.0 MONO=0.7
PTCRA    0.005 pDC=0.8
LAMP5    0.005 pDC=0.7
JCHAIN   0.01  pDC=1.0 Bm=0.1
MZB1     0.02  pDC=1.2 Bm=0.2
SPIB     0.02  pDC=1.3 B=0.7
IRF8     0.05  pDC=2.0 MONO=1.0 DC2=1.5 B=0.8
SCT      0.005 pDC=0.6
TPM2     0.02  pDC=0.6
SMPD3    0.005 pDC=0.5
"""

V0 = 0.15   # variance floor
V1 = 0.35   # variance grows with the gene's peak expression

# Extra per-class offsets (log-prior-like); start from ~0.5 * log(class frequency in a PBMC sample)
BIAS = {c: 0.0 for c in FULL}
BIAS.update({"NK_CD56bright": -7.0, "CD4_TEM": -1.0, "Treg": 1.2, "cDC2": 2.0,
             "CD16_monocyte": -1.5, "B_memory": 1.0, "gamma_delta_T": 0.0, "CD8_naive_T": 0.7})


def parse_table():
    rows = {}
    for line in TABLE.strip().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        gene, default = parts[0], float(parts[1])
        vals = {c: default for c in CLS}
        for kv in parts[2:]:
            k, v = kv.split("=")
            v = float(v)
            for c in GROUPS.get(k, [k]):
                assert c in CLS, (gene, k)
                vals[c] = v
        assert gene not in rows, gene
        rows[gene] = vals
    return rows


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    rows = parse_table()
    order = [CLS[FULL.index(c)] for c in classes]
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for gene, vals in rows.items():
        if gene not in idx:
            continue
        mu = np.array([vals[c] for c in order])
        v = V0 + V1 * mu.max()
        W0[:, idx[gene]] += mu / v
        b -= mu ** 2 / (2 * v)
    for ci, c in enumerate(classes):
        b[ci] += BIAS.get(c, 0.0)
    return {"W0": W0, "b": b}
