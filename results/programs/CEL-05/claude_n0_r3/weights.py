"""Hand-written marker classifier for 16 PBMC populations (Hao et al. 2021, level-2 labels).

Model: a Bernoulli naive-Bayes classifier written in closed form from a hand-made table of
marker-gene detection rates per population (my prior knowledge of 10x 3' PBMC data).

For each gene g and class c I write d[c,g] = probability that the gene is detected in a cell
of class c, and m[g] = the typical log-normalised value of the gene when detected.  The
detection indicator is approximated by z_g = x_g / m_g, so the Bernoulli log-likelihood

    sum_g z_g * logit(d[c,g]) + sum_g log(1 - d[c,g])

is linear in x.  Genes not listed (or the gene-wide default part of a listed gene) cancel in
the argmax, so only class-specific deviations matter.  A softened log prior is added.
"""
import numpy as np

CLASSES = ["B_naive", "B_memory", "CD14_monocyte", "CD16_monocyte", "NK_CD56dim",
           "NK_CD56bright", "cDC2", "pDC", "CD4_naive_T", "CD4_TCM", "CD4_TEM", "Treg",
           "CD8_naive_T", "CD8_TEM", "MAIT", "gamma_delta_T"]
SHORT = ["Bn", "Bm", "M14", "M16", "NKd", "NKb", "cDC2", "pDC",
         "CD4N", "CD4CM", "CD4EM", "Treg", "CD8N", "CD8EM", "MAIT", "gdT"]
GROUPS = {
    "ALL": SHORT,
    "B": ["Bn", "Bm"],
    "Mo": ["M14", "M16"],
    "NK": ["NKd", "NKb"],
    "T4": ["CD4N", "CD4CM", "CD4EM", "Treg"],
    "T8": ["CD8N", "CD8EM"],
    "T": ["CD4N", "CD4CM", "CD4EM", "Treg", "CD8N", "CD8EM", "MAIT", "gdT"],
}

# Test-set class counts given in TASK.md (used for a softened prior).
COUNTS = [471, 598, 3637, 407, 1434, 58, 217, 93, 1352, 805, 327, 115, 682, 1333, 104, 366]

# gene | typical log-level when detected | detection rates (applied left to right)
PROFILE = """
CD3E      |1.8| ALL:.03 NK:.12 NKb:.2 T:.85
CD3D      |1.8| ALL:.03 NK:.15 NKb:.25 T:.85
CD3G      |1.3| ALL:.02 NK:.05 T:.55
TRAC      |1.8| ALL:.02 NK:.05 T:.75 gdT:.25
TRBC1     |1.3| ALL:.02 NK:.05 T:.5 gdT:.25
TRBC2     |1.8| ALL:.03 NK:.08 T:.75 gdT:.35
CD2       |1.3| ALL:.02 NKd:.45 NKb:.6 T:.6 CD4N:.5 CD8N:.5
CD5       |1.3| ALL:.01 B:.03 T:.4 CD8EM:.2 gdT:.07 MAIT:.3
CD6       |1.3| ALL:.01 NK:.03 T:.45 gdT:.3 CD8EM:.35
CD28      |1.3| ALL:.01 T4:.4 CD8N:.35 CD8EM:.15 MAIT:.45 gdT:.08
LCK       |1.3| ALL:.03 NK:.45 T:.6
IL32      |2.2| ALL:.06 NK:.4 NKb:.5 T:.85 CD4N:.4 CD8N:.4
LTB       |2.5| ALL:.15 B:.8 cDC2:.5 pDC:.3 M16:.3 NKd:.15 NKb:.6 T:.8 CD8EM:.35 gdT:.4 MAIT:.7
CD4       |1.3| ALL:.02 T4:.35 M14:.4 M16:.3 cDC2:.3 pDC:.35
CD40LG    |1.3| ALL:.01 T4:.35 Treg:.25 CD8N:.03 CD8EM:.03 MAIT:.04 gdT:.02
CD8A      |1.5| ALL:.01 CD8N:.6 CD8EM:.7 MAIT:.5 gdT:.2 NKd:.12 NKb:.05
CD8B      |1.5| ALL:.01 CD8N:.65 CD8EM:.6 MAIT:.35 gdT:.04 NK:.02
CCR7      |1.3| ALL:.03 B:.3 cDC2:.08 NKb:.15 CD4N:.6 CD4CM:.45 CD4EM:.12 Treg:.4 CD8N:.55 CD8EM:.06 MAIT:.08 gdT:.06
SELL      |1.3| ALL:.1 B:.5 Bm:.3 M14:.35 M16:.08 cDC2:.2 pDC:.35 NKd:.15 NKb:.55 CD4N:.55 CD4CM:.4 CD4EM:.15 Treg:.35 CD8N:.55 CD8EM:.12 MAIT:.15 gdT:.15
LEF1      |1.3| ALL:.02 B:.04 CD4N:.6 CD4CM:.35 CD4EM:.1 Treg:.3 CD8N:.65 CD8EM:.07 MAIT:.1 gdT:.12
TCF7      |1.3| ALL:.02 NKb:.2 NKd:.05 CD4N:.6 CD4CM:.55 CD4EM:.4 Treg:.45 CD8N:.6 CD8EM:.25 MAIT:.5 gdT:.35
NOSIP     |1.3| ALL:.15 Bn:.25 CD4N:.5 CD8N:.5 CD4CM:.35 Treg:.3
FHIT      |1.3| ALL:.03 CD4N:.35 CD4CM:.15 CD8N:.3 Treg:.1
LRRN3     |1.3| ALL:.01 CD4N:.2 CD8N:.2 CD4CM:.05
MAL       |1.3| ALL:.03 CD4N:.5 CD4CM:.45 Treg:.4 CD4EM:.3 CD8N:.3 CD8EM:.08 MAIT:.15 gdT:.1
PIK3IP1   |1.3| ALL:.1 T:.3 CD4N:.55 CD8N:.55 CD4CM:.4
S100B     |1.3| ALL:.01 CD8N:.25 CD8EM:.04 MAIT:.03
LINC02446 |1.3| ALL:.01 CD8N:.25 CD8EM:.04
S100A4    |2.5| ALL:.2 Bm:.4 Mo:.9 cDC2:.9 pDC:.25 NKd:.7 NKb:.5 CD4N:.15 CD4CM:.6 CD4EM:.85 Treg:.6 CD8N:.12 CD8EM:.85 MAIT:.85 gdT:.8
ANXA1     |1.8| ALL:.1 M14:.6 M16:.3 cDC2:.3 NK:.3 CD4N:.12 CD4CM:.45 CD4EM:.6 Treg:.35 CD8N:.08 CD8EM:.5 MAIT:.85 gdT:.6
AQP3      |1.3| ALL:.03 CD4N:.2 CD4CM:.5 CD4EM:.45 Treg:.25 CD8N:.08 CD8EM:.2 MAIT:.3 gdT:.2
ITGB1     |1.3| ALL:.05 Mo:.2 Bm:.15 CD4N:.15 CD4CM:.45 CD4EM:.5 Treg:.5 CD8N:.06 CD8EM:.35 MAIT:.4 gdT:.3
IL7R      |1.8| ALL:.03 M14:.08 NKb:.3 NKd:.04 CD4N:.55 CD4CM:.75 CD4EM:.75 Treg:.3 CD8N:.35 CD8EM:.2 MAIT:.85 gdT:.3
KLRB1     |2.0| ALL:.02 NKd:.5 NKb:.45 CD4N:.03 CD4CM:.25 CD4EM:.55 Treg:.15 CD8N:.02 CD8EM:.3 MAIT:.95 gdT:.55
GZMK      |1.8| ALL:.01 NKd:.12 NKb:.75 CD4CM:.05 CD4EM:.55 Treg:.04 CD8N:.03 CD8EM:.55 MAIT:.75 gdT:.3
CCL5      |3.2| ALL:.04 Mo:.05 NKd:.9 NKb:.6 CD4N:.05 CD4CM:.2 CD4EM:.85 Treg:.12 CD8N:.1 CD8EM:.98 MAIT:.95 gdT:.95
GZMA      |2.2| ALL:.02 NKd:.95 NKb:.7 CD4CM:.05 CD4EM:.5 Treg:.05 CD8N:.03 CD8EM:.85 MAIT:.8 gdT:.9
NKG7      |3.0| ALL:.05 Mo:.1 pDC:.15 NKd:.99 NKb:.95 CD4N:.04 CD4CM:.08 CD4EM:.5 Treg:.07 CD8N:.06 CD8EM:.95 MAIT:.85 gdT:.95
GZMH      |2.0| ALL:.01 NKd:.4 NKb:.05 CD4EM:.25 CD8EM:.7 MAIT:.1 gdT:.6
GZMB      |2.3| ALL:.01 pDC:.85 NKd:.9 NKb:.3 CD4EM:.08 CD8EM:.4 MAIT:.08 gdT:.5
GNLY      |3.5| ALL:.04 NKd:.99 NKb:.9 CD4EM:.25 CD8EM:.7 MAIT:.4 gdT:.9
PRF1      |1.5| ALL:.01 NKd:.9 NKb:.6 CD4EM:.2 CD8EM:.6 MAIT:.3 gdT:.7
FGFBP2    |1.8| ALL:.01 NKd:.7 NKb:.05 CD4EM:.1 CD8EM:.45 gdT:.4 MAIT:.03
CST7      |1.5| ALL:.02 NKd:.8 NKb:.6 CD4EM:.3 CD8EM:.7 MAIT:.5 gdT:.7
KLRD1     |1.5| ALL:.01 NKd:.9 NKb:.9 CD4EM:.1 CD8EM:.5 MAIT:.5 gdT:.7
KLRG1     |1.3| ALL:.01 NKd:.4 NKb:.2 CD4CM:.12 CD4EM:.4 Treg:.1 CD8EM:.5 MAIT:.5 gdT:.5
CCL4      |1.8| ALL:.03 M14:.1 NKd:.6 NKb:.4 CD4EM:.15 CD8EM:.5 MAIT:.4 gdT:.5
CX3CR1    |1.3| ALL:.01 M16:.5 M14:.05 NKd:.35 CD8EM:.3 gdT:.25 CD4EM:.08
SLC4A10   |1.3| ALL:.005 MAIT:.5
TRAV1-2   |1.5| ALL:.01 MAIT:.6 CD8EM:.03 CD4EM:.02
NCR3      |1.3| ALL:.02 NK:.3 CD8EM:.15 MAIT:.55 gdT:.3
CXCR6     |1.3| ALL:.01 CD4EM:.15 CD8EM:.15 MAIT:.45 gdT:.1
PRSS35    |1.3| ALL:.005 MAIT:.3
ZBTB16    |1.3| ALL:.01 NK:.2 MAIT:.35 gdT:.25
ME1       |1.3| ALL:.02 MAIT:.3
RORC      |1.3| ALL:.01 CD4EM:.06 MAIT:.2
DPP4      |1.3| ALL:.02 CD4N:.15 CD4CM:.25 CD4EM:.3 MAIT:.4
CCR6      |1.3| ALL:.01 B:.4 CD4CM:.2 CD4EM:.25 MAIT:.5
TRDC      |1.8| ALL:.01 NKd:.45 NKb:.6 CD8EM:.05 MAIT:.03 gdT:.9
TRGC1     |1.5| ALL:.005 NK:.04 gdT:.4 CD8EM:.02
TRGC2     |1.5| ALL:.01 NK:.08 CD8N:.05 CD8EM:.3 MAIT:.1 gdT:.65
TRDV2     |1.5| ALL:.003 gdT:.6
TRGV9     |1.5| ALL:.003 gdT:.6
KLRC1     |1.3| ALL:.01 NKd:.4 NKb:.8 gdT:.4 CD8EM:.1 MAIT:.03
KLRF1     |1.5| ALL:.005 NK:.7 gdT:.06 CD8EM:.03
TYROBP    |2.8| ALL:.04 Mo:.99 cDC2:.9 pDC:.7 NK:.95 gdT:.3 CD8EM:.15 MAIT:.05
FCER1G    |2.3| ALL:.03 Mo:.99 cDC2:.9 pDC:.8 NKd:.85 NKb:.9 gdT:.15 CD8EM:.05
SH2D1B    |1.3| ALL:.005 NKd:.4 NKb:.3 gdT:.03
NCAM1     |1.3| ALL:.005 NKd:.15 NKb:.6 gdT:.04 CD8EM:.02
SPON2     |1.5| ALL:.01 NKd:.7 NKb:.3 CD8EM:.2 gdT:.3
FCGR3A    |2.2| ALL:.01 M16:.95 M14:.15 cDC2:.05 NKd:.8 NKb:.15 CD8EM:.1 gdT:.15
IL2RB     |1.3| ALL:.02 NK:.7 CD8EM:.3 gdT:.4 MAIT:.2
CD160     |1.3| ALL:.01 NKd:.3 NKb:.2 CD8EM:.1 gdT:.2
XCL1      |1.5| ALL:.005 NKb:.6 NKd:.08 gdT:.06 CD8EM:.02
XCL2      |1.5| ALL:.01 NKb:.55 NKd:.15 gdT:.1 CD8EM:.03
SPINK2    |1.3| ALL:.005 NKb:.4
MS4A1     |2.0| ALL:.01 B:.85
CD79A     |2.3| ALL:.01 B:.9 pDC:.2
CD79B     |1.8| ALL:.03 B:.85 pDC:.2
BANK1     |1.3| ALL:.01 Bn:.5 Bm:.6
CD22      |1.3| ALL:.01 B:.4
CD19      |1.3| ALL:.005 B:.35
PAX5      |1.3| ALL:.005 B:.35
IGHM      |2.5| ALL:.05 Bn:.92 Bm:.6 pDC:.15
IGHD      |1.5| ALL:.01 Bn:.65 Bm:.2
TCL1A     |2.0| ALL:.01 Bn:.75 Bm:.2 pDC:.4
FCER2     |1.3| ALL:.005 Bn:.45 Bm:.12
IL4R      |1.3| ALL:.05 Bn:.5 Bm:.25 M14:.1
TNFRSF13B |1.3| ALL:.005 Bn:.03 Bm:.35
AIM2      |1.3| ALL:.01 Bn:.05 Bm:.3 pDC:.05
COCH      |1.3| ALL:.003 Bm:.15
SSPN      |1.3| ALL:.005 Bn:.04 Bm:.2
IGHA1     |2.5| ALL:.04 Bm:.3
IGHG1     |2.5| ALL:.03 Bm:.2
CD27      |1.3| ALL:.02 Bn:.05 Bm:.3 CD4N:.5 CD4CM:.5 CD4EM:.4 Treg:.5 CD8N:.5 CD8EM:.35 MAIT:.4 gdT:.2
HLA-DRA   |3.2| ALL:.05 B:.99 Mo:.99 cDC2:.99 pDC:.97 Treg:.15 CD4EM:.08 CD8EM:.08
LYZ       |4.0| ALL:.2 B:.15 Mo:.99 cDC2:.99 pDC:.3
S100A8    |3.5| ALL:.15 M14:.99 M16:.6 cDC2:.6
S100A9    |3.8| ALL:.2 M14:.99 M16:.8 cDC2:.7
VCAN      |1.8| ALL:.01 M14:.85 M16:.2 cDC2:.3
FCN1      |2.5| ALL:.02 M14:.95 M16:.85 cDC2:.3
CD14      |1.8| ALL:.01 M14:.8 M16:.2 cDC2:.15
CSF3R     |1.3| ALL:.02 M14:.6 M16:.3
MNDA      |1.8| ALL:.02 B:.05 M14:.85 M16:.6 cDC2:.3
CTSS      |2.5| ALL:.1 NK:.2 Mo:.95 cDC2:.9 pDC:.4
CST3      |3.0| ALL:.05 Mo:.99 cDC2:.99 pDC:.9
LST1      |2.3| ALL:.05 M14:.75 M16:.95 cDC2:.6
AIF1      |2.5| ALL:.05 Mo:.95 cDC2:.9 pDC:.3
CDKN1C    |1.5| ALL:.005 M16:.7 M14:.04
MS4A7     |1.5| ALL:.005 M16:.8 M14:.3
HES4      |1.3| ALL:.005 M16:.5 M14:.03
RHOC      |1.3| ALL:.03 M16:.6 M14:.1 NKd:.2
LILRB2    |1.3| ALL:.01 M16:.5 M14:.3 cDC2:.1
TCF7L2    |1.3| ALL:.01 M16:.5 M14:.1
SIGLEC10  |1.3| ALL:.005 M16:.3 M14:.02
C1QA      |1.5| ALL:.005 M16:.3 M14:.02
FCER1A    |1.8| ALL:.005 cDC2:.8 M14:.04
CD1C      |1.5| ALL:.005 cDC2:.6 B:.06
CLEC10A   |1.5| ALL:.005 cDC2:.65 M14:.04
ENHO      |1.3| ALL:.005 cDC2:.3
PLD4      |1.5| ALL:.01 cDC2:.4 pDC:.9
LILRA4    |1.8| ALL:.003 pDC:.8
IL3RA     |1.3| ALL:.01 pDC:.5
CLEC4C    |1.3| ALL:.003 pDC:.35
SERPINF1  |1.5| ALL:.005 pDC:.7
ITM2C     |2.0| ALL:.05 B:.3 cDC2:.3 pDC:.95
TCF4      |1.5| ALL:.03 B:.3 M16:.1 cDC2:.15 pDC:.9
JCHAIN    |1.8| ALL:.01 B:.05 pDC:.7
MZB1      |1.5| ALL:.01 B:.1 pDC:.7
PTCRA     |1.3| ALL:.003 pDC:.4
SMPD3     |1.3| ALL:.003 pDC:.3
TPM2      |1.3| ALL:.01 pDC:.4
SPIB      |1.3| ALL:.01 B:.4 pDC:.7
IRF7      |1.3| ALL:.2 pDC:.9
IRF8      |1.3| ALL:.02 B:.5 Mo:.4 cDC2:.7 pDC:.9
FOXP3     |1.3| ALL:.003 CD4CM:.02 CD4EM:.02 Treg:.5
IL2RA     |1.3| ALL:.005 CD4N:.03 CD4CM:.1 CD4EM:.05 Treg:.5
RTKN2     |1.3| ALL:.005 CD4CM:.02 Treg:.35
CTLA4     |1.3| ALL:.01 CD4N:.03 CD4CM:.1 CD4EM:.1 Treg:.5
TIGIT     |1.3| ALL:.01 NK:.08 CD4CM:.1 CD4EM:.15 CD8EM:.2 MAIT:.1 gdT:.2 Treg:.55
IKZF2     |1.3| ALL:.03 NK:.1 gdT:.2 Treg:.4
FCRL3     |1.3| ALL:.01 B:.05 NK:.2 CD8EM:.1 Treg:.3
LAIR2     |1.3| ALL:.005 Treg:.25
AC133644.2|1.3| ALL:.003 Treg:.25
TNFRSF4   |1.3| ALL:.01 CD4CM:.1 Treg:.3
BATF      |1.3| ALL:.05 CD4CM:.25 CD4EM:.2 Treg:.4
"""

D_MIN, D_MAX = 0.03, 0.97
PRIOR_STRENGTH = 0.5


def parse_profile(text=PROFILE):
    """Return list of (gene, m, d[16])."""
    col = {s: i for i, s in enumerate(SHORT)}
    rows = []
    for line in text.strip().splitlines():
        gene, m, spec = [p.strip() for p in line.split("|")]
        d = np.zeros(len(SHORT))
        for tok in spec.split():
            key, val = tok.split(":")
            members = GROUPS.get(key, [key])
            for s in members:
                d[col[s]] = float(val)
        rows.append((gene, float(m), d))
    return rows


def build(features, classes):
    assert list(classes) == CLASSES, classes
    idx = {g: i for i, g in enumerate(features)}
    C, G = len(classes), len(features)
    W0 = np.zeros((C, G))
    b = np.zeros(C)
    for gene, m, d in parse_profile():
        if gene not in idx:
            continue
        d = np.clip(d, D_MIN, D_MAX)
        W0[:, idx[gene]] += np.log(d / (1 - d)) / m
        b += np.log(1 - d)
    prior = np.array(COUNTS, float)
    b += PRIOR_STRENGTH * np.log(prior / prior.sum())
    # Remove per-gene / global constants (do not change the argmax) for tidiness.
    W0 -= W0.mean(axis=0, keepdims=True)
    b -= b.mean()
    return {"W0": W0.astype(np.float64), "b": b.astype(np.float64)}
