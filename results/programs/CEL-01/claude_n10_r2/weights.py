import numpy as np

# Hand-written Bernoulli naive-Bayes-style classifier.
# For each marker gene I state, from prior knowledge of PBMC 10x 3' data, the approximate
# fraction of cells of each class in which the gene is detected (>= 1 UMI).
# A detected gene with 1 UMI gives x ~ 1.1-1.4, so d = x / X1 is used as a soft detection indicator.
# logit_c = sum_g d_g * logit(p_cg) + sum_g log(1 - p_cg) + log prior_c
#
# Columns: B, Mono, NK, CD4mem, CD8naive, CD4naive, Treg
# A row with 4 numbers means: B, Mono, NK, T (same value for all four T classes).

TABLE = """
# ---- B cell ----
CD79A      .85 .03 .02 .02
CD79B      .75 .05 .05 .05
MS4A1      .80 .02 .02 .02
CD19       .30 .01 .01 .01
BANK1      .50 .02 .01 .01
CD22       .30 .01 .01 .01
IGHM       .75 .05 .03 .03
IGHD       .45 .01 .01 .01
IGKC       .80 .10 .08 .08
TCL1A      .50 .01 .01 .01
VPREB3     .35 .01 .01 .01
LINC00926  .25 .01 .01 .01
FCER2      .25 .01 .01 .01
TNFRSF13C  .30 .01 .01 .01
PAX5       .25 .01 .01 .01
FCRL1      .20 .01 .01 .01
CD74       .99 .98 .60 .50
HLA-DRA    .97 .95 .25 .15
HLA-DQA1   .50 .40 .02 .02
# ---- CD14 monocyte ----
LYZ        .50 .99 .40 .35
S100A8     .25 .98 .20 .15
S100A9     .35 .99 .30 .25
S100A12    .02 .60 .02 .02
FCN1       .05 .90 .05 .02
VCAN       .02 .75 .02 .01
CD14       .02 .60 .02 .01
CST3       .20 .97 .20 .05
CSF3R      .02 .55 .05 .02
MNDA       .05 .70 .10 .01
LST1       .10 .80 .20 .05
AIF1       .15 .85 .15 .05
CTSS       .30 .90 .40 .10
CD68       .05 .60 .10 .03
SERPINA1   .03 .60 .02 .01
MS4A6A     .02 .45 .01 .01
LGALS2     .02 .50 .01 .01
FCER1G     .05 .90 .75 .03
TYROBP     .05 .95 .90 .05
CD36       .01 .45 .01 .01
# ---- NK ----
KLRD1      .01 .01 .70 .05
KLRF1      .01 .01 .50 .01
PRF1       .02 .02 .70 .05
GZMB       .02 .02 .65 .02
FGFBP2     .01 .01 .55 .02
SPON2      .01 .01 .50 .02
FCGR3A     .02 .08 .60 .02
TRDC       .01 .01 .40 .03
HOPX       .01 .02 .40 .03
SH2D1B     .01 .01 .25 .01
KLRC1      .01 .01 .20 .01
CD247      .02 .02 .60 .45
GNLY       .05 .05 .95 .08 .05 .02 .03
NKG7       .05 .05 .95 .15 .10 .05 .08
CST7       .02 .03 .70 .10 .05 .02 .05
GZMA       .02 .02 .70 .15 .05 .02 .05
CTSW       .02 .02 .70 .10 .15 .05 .08
# ---- T ----
CD3E       .03 .03 .25 .85
CD3D       .03 .03 .15 .80
CD3G       .02 .02 .10 .55
TRAC       .02 .02 .10 .80
TRBC2      .03 .03 .20 .75
TRBC1      .02 .02 .10 .50
CD5        .01 .01 .01 .45
CD6        .01 .01 .01 .40
CD28       .01 .01 .01 .35
BCL11B     .01 .01 .05 .55
CD2        .03 .03 .60 .75 .55 .55 .70
LCK        .05 .03 .60 .65
LTB        .50 .15 .15 .85
# ---- CD4 vs CD8 ----
CD8A       .01 .01 .25 .03 .75 .03 .03
CD8B       .01 .01 .03 .04 .80 .04 .04
CD4        .01 .30 .01 .35 .03 .35 .40
CD40LG     .01 .01 .01 .35 .03 .30 .20
S100B      .01 .01 .01 .01 .15 .01 .01
LINC02446  .01 .01 .01 .01 .25 .01 .01
CRTAM      .01 .01 .03 .02 .15 .01 .02
NELL2      .01 .01 .05 .05 .40 .05 .04
# ---- naive ----
CCR7       .30 .02 .02 .45 .65 .70 .45
SELL       .35 .40 .30 .40 .55 .55 .40
LEF1       .03 .01 .02 .30 .65 .65 .35
TCF7       .03 .02 .10 .55 .70 .70 .45
NOSIP      .20 .10 .15 .25 .45 .45 .30
LRRN3      .01 .01 .01 .05 .25 .20 .05
FHIT       .05 .02 .05 .10 .20 .25 .10
PIK3IP1    .30 .10 .20 .45 .60 .60 .40
MAL        .02 .01 .02 .30 .25 .50 .30
TSHZ2      .01 .01 .01 .05 .03 .15 .05
SOX4       .10 .02 .02 .03 .10 .10 .03
PECAM1     .02 .20 .30 .05 .15 .15 .05
BACH2      .20 .02 .05 .10 .20 .20 .10
# ---- memory ----
S100A4     .20 .90 .85 .80 .30 .35 .75
ANXA1      .10 .60 .70 .60 .25 .30 .50
LGALS1     .10 .60 .70 .45 .15 .15 .45
KLRB1      .02 .02 .40 .40 .05 .05 .15
AQP3       .02 .02 .05 .40 .10 .15 .20
IL32       .05 .05 .50 .85 .55 .55 .85
ITGB1      .10 .30 .20 .40 .15 .15 .40
CRIP1      .10 .30 .40 .30 .15 .15 .25
VIM        .50 .90 .80 .75 .55 .55 .70
AHNAK      .20 .30 .60 .40 .20 .20 .30
TIMP1      .10 .50 .20 .35 .15 .15 .40
S100A11    .20 .90 .60 .55 .25 .25 .50
CCL5       .02 .03 .60 .25 .05 .03 .08
GZMK       .01 .01 .10 .15 .04 .02 .03
# ---- Treg ----
TNFRSF4    .01 .01 .01 .10 .01 .02 .30
TNFRSF18   .01 .01 .02 .03 .01 .01 .20
FOXP3      .01 .01 .01 .02 .01 .01 .40
IL2RA      .01 .01 .01 .05 .01 .03 .40
CTLA4      .01 .01 .01 .10 .02 .02 .50
TIGIT      .01 .01 .05 .15 .03 .02 .50
RTKN2      .01 .01 .01 .02 .01 .01 .30
IKZF2      .01 .01 .15 .05 .03 .02 .30
FCRL3      .05 .01 .10 .03 .01 .01 .25
LAIR2      .01 .01 .01 .02 .01 .01 .20
BATF       .05 .02 .05 .20 .05 .05 .40
IL7R       .03 .05 .05 .80 .55 .70 .35
ICOS       .01 .01 .01 .20 .03 .05 .35
GATA3      .01 .01 .20 .25 .10 .20 .35
CCR4       .01 .01 .01 .15 .01 .03 .25
DUSP4      .02 .02 .05 .10 .02 .02 .25
AC133644.2 .01 .01 .01 .02 .01 .01 .20
GZMH       .01 .01 .50 .05 .02 .01 .02
"""

# Extra mixture components: (class index, overrides of the parent class profile).
# CD45RA+ CD45RO- CD8 T cells include cytotoxic TEMRA cells besides truly naive ones.
TEMRA = """
GNLY .75
NKG7 .95
CST7 .80
GZMA .70
CTSW .80
PRF1 .60
GZMB .50
GZMH .70
FGFBP2 .55
SPON2 .30
KLRD1 .55
KLRF1 .03
FCGR3A .25
TRDC .05
HOPX .40
SH2D1B .02
KLRC1 .03
CCL5 .95
GZMK .10
CCR7 .08
SELL .15
LEF1 .10
TCF7 .30
NOSIP .25
LRRN3 .02
PIK3IP1 .35
FHIT .05
S100A4 .85
ANXA1 .60
LGALS1 .70
KLRB1 .20
AQP3 .05
IL32 .85
ITGB1 .40
CRIP1 .40
VIM .80
AHNAK .70
TIMP1 .20
S100A11 .60
IL7R .20
CD8A .80
CD8B .65
CD2 .80
CD247 .70
TYROBP .25
FCER1G .10
S100B .02
LINC02446 .02
CRTAM .15
NELL2 .25
GATA3 .10
MAL .05
LTB .30
BACH2 .05
SOX4 .03
PECAM1 .25
"""

# test-set class counts (B, Mono, NK, CD4mem, CD8n, CD4n, Treg)
COUNTS = np.array([245, 657, 389, 461, 197, 409, 85], dtype=float)
PRIOR_STRENGTH = 0.0   # 0 = uniform prior (favours macro-F1), 1 = full class prior
X1 = 1.25              # typical x value of a gene detected with one UMI
P_MIN, P_MAX = 0.01, 0.99
# small manual nudges of class log-odds (B, Mono, NK, CD4mem, CD8n, CD4n, Treg)
BIAS_SHIFT = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0])


def parse_table():
    rows = []
    for line in TABLE.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        gene, vals = parts[0], [float(v) for v in parts[1:]]
        if len(vals) == 4:
            vals = vals[:3] + [vals[3]] * 4
        assert len(vals) == 7, line
        rows.append((gene, np.array(vals)))
    return rows


def parse_overrides(text):
    out = {}
    for line in text.strip().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            g, v = line.split()
            out[g] = float(v)
    return out


# (class index, override table, log weight of the component inside its class)
# CD4 effector-memory / cytotoxic CD4 cells (CCL5, GZMK, NKG7 ...)
CD4_TEM = """
CCL5 .80
GZMK .40
NKG7 .60
GZMA .50
GZMH .20
CST7 .50
CTSW .40
GNLY .30
PRF1 .20
KLRB1 .60
KLRD1 .15
IL7R .70
CCR7 .15
SELL .20
LEF1 .15
TCF7 .45
PIK3IP1 .35
NOSIP .20
MAL .15
LRRN3 .02
FHIT .05
S100A4 .90
ANXA1 .70
LGALS1 .60
ITGB1 .50
AHNAK .60
AQP3 .35
IL32 .90
CD2 .85
CD247 .55
LTB .60
"""

# CD45RA+ "naive" Tregs: Treg program, but naive-like (CCR7, LEF1, SELL high; S100A4 etc. low)
TREG_NAIVE = """
FOXP3 .35
IL2RA .30
RTKN2 .25
IKZF2 .30
CTLA4 .35
TIGIT .30
FCRL3 .20
LAIR2 .15
TNFRSF4 .15
TNFRSF18 .10
BATF .20
ICOS .15
CCR4 .10
DUSP4 .10
IL7R .30
CCR7 .70
SELL .55
LEF1 .55
TCF7 .60
NOSIP .40
PIK3IP1 .55
MAL .45
TSHZ2 .10
LRRN3 .10
FHIT .15
S100A4 .35
ANXA1 .30
LGALS1 .20
ITGB1 .20
CRIP1 .15
TIMP1 .20
S100A11 .25
AHNAK .20
VIM .55
IL32 .70
AQP3 .10
KLRB1 .05
HLA-DRA .05
"""

# (A naive-Treg component, TREG_NAIVE above, was tried and did not help on dev; not used.)
COMPONENTS = [(4, TEMRA, -1.3), (3, CD4_TEM, -1.0)]


def nb_weights(idx, nfeat, P):
    """P: dict gene -> array of detection rates (k,). Returns W (k, nfeat), b (k,)."""
    k = len(next(iter(P.values())))
    W = np.zeros((k, nfeat))
    b = np.zeros(k)
    for gene, p in P.items():
        if gene not in idx:
            continue
        p = np.clip(p, P_MIN, P_MAX)
        W[:, idx[gene]] += np.log(p / (1 - p)) / X1
        b += np.log(1 - p)
    return W, b


def build(features, classes):
    expected = ["B_cell", "CD14_monocyte", "NK_cell", "CD4_memory_T",
                "CD8_naive_T", "CD4_naive_T", "Treg"]
    assert list(classes) == expected
    idx = {g: i for i, g in enumerate(features)}
    nfeat = len(features)
    rows = parse_table()
    P = {g: p for g, p in rows}
    W0, b = nb_weights(idx, nfeat, P)
    b = b + PRIOR_STRENGTH * np.log(COUNTS / COUNTS.sum()) + BIAS_SHIFT

    # extra components: class logit = max(main, comp) = main + relu(comp - main)
    W1, b1, W2 = [], [], []
    for c, text, logw in COMPONENTS:
        ov = parse_overrides(text)
        Pc = {g: np.array([ov.get(g, p[c])]) for g, p in rows}
        for g, v in ov.items():
            if g not in Pc:
                Pc[g] = np.array([v])
        # genes only in overrides must also be in main table for a fair comparison
        Wc, bc = nb_weights(idx, nfeat, Pc)
        Wc = Wc[0]
        bc = bc[0] + logw + PRIOR_STRENGTH * np.log(COUNTS[c] / COUNTS.sum()) + BIAS_SHIFT[c]
        W1.append(Wc - W0[c])
        b1.append(bc - b[c])
        w2 = np.zeros(7)
        w2[c] = 1.0
        W2.append(w2)
    out = {"W0": W0, "b": b}
    if W1:
        out["W1"] = np.array(W1)
        out["b1"] = np.array(b1)
        out["W2"] = np.array(W2).T
    return out
