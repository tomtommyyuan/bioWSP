import re

import numpy as np

# Hand-set marker-gene model. Every weight comes from prior knowledge of immune-cell
# gene expression; nothing is fitted to data.
#
# logit_k = b_k + sum_g W0[k, g] * x_g, with x_g = ln(1 + CP10k).
# A detected transcript typically gives x ~ 1.5-4, so each weight is roughly
# "evidence (in logits) per detection".

B, MONO, CD34, NK, MEM4, NAI8, NAI4, TREG = (
    "B_cell", "CD14_monocyte", "CD34_progenitor", "NK_cell",
    "CD4_memory_T", "CD8_naive_T", "CD4_naive_T", "Treg")
T_ALL = [MEM4, NAI8, NAI4, TREG]
CD4S = [MEM4, NAI4, TREG]

MARKERS = []  # list of (gene, {class: weight})


def add(genes, cls_w):
    for g in genes:
        MARKERS.append((g, dict(cls_w)))


def each(classes, w):
    return {c: w for c in classes}


# =============================== lineage =======================================
# --- B cells
add(["CD79A", "CD79B", "MS4A1", "CD19", "BANK1", "TCL1A", "VPREB3", "CD22",
     "FCRLA", "LINC00926", "FCER2", "BLK", "SPIB", "TNFRSF13C", "FCRL1",
     "FCRL2", "FCRL5", "PAX5", "STAP1", "KIAA0125", "IGLL5", "CR2", "IGJ",
     "TCL1B", "BLNK", "POU2AF1", "CD72", "HVCN1", "EBF1", "SWAP70_x"],
    {B: 1.0})
add(["MEF2C", "IRF8", "CD37", "CD74", "HLA-DQA1", "HLA-DQB1", "HLA-DOB",
     "HLA-DMB", "HLA-DMA"], {B: 0.4, MONO: 0.2})
add(["HLA-DRA", "HLA-DRB1", "HLA-DRB5", "HLA-DPA1", "HLA-DPB1"],
    {B: 0.4, MONO: 0.4, CD34: 0.3})

# --- CD14 monocytes (strongly specific)
add(["LYZ", "S100A8", "S100A9", "FCN1", "CD14", "LGALS2", "CSTA", "VCAN",
     "MNDA", "S100A12", "FPR1", "SERPINA1", "CD68", "MS4A6A", "CFD", "KCTD12",
     "CD36", "RBP7", "MAFB", "NCF2", "C5AR1", "CSF1R", "LILRB2", "MS4A7",
     "CD163", "TNFAIP2", "CYBB", "FGL2", "PLAUR", "ITGAM", "LGALS3", "CEBPD",
     "CEBPB", "FCGR1A", "CD300E", "ASGR1", "VNN2", "CDA", "CLEC7A"],
    {MONO: 0.8})
add(["CPVL", "CLEC12A", "GRN", "MPEG1", "CTSS", "TYMP", "LST1", "AIF1",
     "CST3", "BRI3", "APLP2", "NAGA", "CTSZ", "CTSB", "SPI1", "PSAP", "LYN",
     "IFI30", "DUSP6", "NCF1", "SLC11A1"],
    {MONO: 0.4})
add(["CEBPA", "CSF3R_x"], {MONO: 0.3, CD34: 0.5})
add(["FTL", "FTH1", "SAT1", "TYROBP", "FCER1G", "LGALS1_x", "OAZ1_x", "TIMP1"],
    {MONO: 0.3})

# --- CD34+ progenitors
add(["CD34", "SPINK2", "PRSS57", "CRHBP", "GATA2", "KIT", "FLT3", "PROM1",
     "EGFL7", "AVP", "MLLT3", "CYTL1", "NPR3", "MEIS1", "HLF", "ERG",
     "C1QTNF4", "BAALC", "FAM30A", "ZNF521", "MPO", "ELANE", "AZU1", "PRTN3",
     "CTSG", "MS4A3", "CPA3", "HDC", "GATA1", "KLF1", "DNTT", "VPREB1",
     "NREP", "SMIM24", "ANGPT1", "MYCN", "SOX4", "CD38_x", "TFRC", "APOC1",
     "PLAC8_x", "CLEC11A", "PDZRN4", "MECOM", "HOXA9", "HOXA10", "SPN_x",
     "CALN1", "IGLL1", "RUNX1_x", "CDK6", "IGFBP7", "MYB", "STMN1", "SERPINB1",
     "ITM2C", "MDK", "TSC22D1", "LAPTM4B", "FHL1", "HPGDS", "CLEC9A_x",
     "PPA1", "NPM1_x", "GYPC", "H2AFY", "MKI67", "TOP2A", "TYMS", "PCNA"],
    {CD34: 1.0})
add(["HOPX"], {CD34: 0.6, NK: 0.3})
add(["TUBA1B", "TUBB", "HMGB1", "HMGB2", "H2AFZ", "NME1", "NPM1", "PRDX1",
     "SNHG8", "C1QBP", "NME4"],
    {CD34: 0.4})

# --- NK cells
add(["GNLY", "NKG7", "GZMB", "PRF1", "KLRD1", "KLRF1", "FGFBP2", "CTSW",
     "SPON2", "CST7", "NCAM1", "XCL1", "XCL2", "KLRC1", "KLRC2", "KLRC3",
     "KIR2DL1", "KIR2DL3", "KIR2DL4", "KIR3DL1", "KIR3DL2", "KIR2DS4",
     "SH2D1B", "NCR1", "NCR3", "FCGR3A", "AKR1C3", "CLIC3", "TBX21",
     "S1PR5", "B3GAT1", "SAMD3", "TTC38", "MYOM2", "LAIR2", "IL2RB",
     "PTGDR", "CD160", "GZMH", "IGFBP7", "KLRB1_x", "TXK_x", "CD7", "HCST",
     "MATK", "ID2", "PLAC8", "IFITM2", "CD247", "CCL4", "CCL3", "GZMA",
     "CD38", "FCER1G", "TYROBP", "SH2D2A", "ZBTB16", "ADGRG1", "GPR56",
     "PRSS23", "C1orf21", "PLEKHF1", "LDB2", "PDGFD", "EOMES", "RAMP1"],
    {NK: 0.8})
add(["CCL5"], {NK: 0.4, MEM4: 0.4, NAI8: 0.2})

# =============================== T cells =======================================
add(["CD3E", "CD3D", "CD3G", "CD5", "CD6", "CD28", "TRAT1", "BCL11B",
     "THEMIS", "UBASH3A", "SIT1", "CAMK4", "LEF1", "TCF7", "IL7R", "CD27",
     "ITK", "LAT", "LCK", "ZAP70", "CD2", "RHOH", "GIMAP7", "GIMAP4",
     "GIMAP5", "GIMAP1", "GIMAP2", "SPOCK2", "CD96", "TRBV11-2", "FYB",
     "ICOS_x", "TC2N", "OXNAD1", "SKAP1", "CD247_x"],
    each(T_ALL, 0.8))
add(["LTB", "LDHB", "NOSIP", "CCR7", "SELL", "MAL", "AQP3", "IL32"],
    each(T_ALL, 0.3))

# ---------------- CD8 vs CD4 -------------------------------------------------
add(["CD8B"], {NAI8: 3.0})
add(["CD8A"], {NAI8: 2.5, NK: 0.3})
add(["CRTAM", "S100B", "ZNF683", "CD248", "KLRK1", "AC092580.4"],
    {NAI8: 0.5})
add(["NELL2", "RGS10"], {NAI8: 0.2})
# CD8+CD45RA+ sorts also contain TEMRA-like cytotoxic CD8 cells (CD3+, so not NK)
add(["GZMH", "GNLY", "FGFBP2", "GZMB", "PRF1", "KLRD1"], {NAI8: 0.5})
add(["NKG7"], {NAI8: 0.3})
# CD40L: conventional CD4 T cells, low in Treg
add(["CD40LG"], {MEM4: 0.6, NAI4: 0.4, TREG: -0.3})
add(["CD4", "ANKRD55", "TSHZ2", "TRABD2A", "ICOS", "MAF",
     "IL6ST", "CTLA4_x", "TNFRSF4_x", "CDCA7_x", "SESN3_x", "FAM134B"],
    each(CD4S, 0.7))

# ---------------- naive vs memory --------------------------------------------
NAIVE_GENES = ["CCR7", "SELL", "LEF1", "TCF7", "NOSIP", "PIK3IP1", "FHIT",
               "MAL", "TXK", "BACH2", "SATB1", "LDHB", "PRKCQ-AS1", "RCAN3",
               "ADTRP", "NUCB2", "LRRN3", "CHI3L2", "MYC", "NOG", "TMIGD2",
               "ACTN1", "EPHX2", "APBA2", "NT5E", "FAM102A", "AK5", "PLAG1",
               "LINC00402", "SERINC5", "CR2_x", "SOX4_x", "AIF1_x", "IL6ST_x",
               "VIPR1", "CCR7_x", "ABLIM1", "TRABD2A_x", "MLLT3_x", "ZNF101",
               "SLC2A3_x", "LRRC75A-AS1", "SNHG8_x"]
add(NAIVE_GENES, {NAI8: 0.5, NAI4: 0.5})

MEMORY_GENES = ["S100A4", "ANXA1", "S100A10", "S100A11", "LGALS1", "VIM",
                "CRIP1", "AHNAK", "PLP2", "SH3BGRL3", "EMP3", "TIMP1",
                "ITGB1", "KLRB1", "PRDM1", "ANXA2", "MYO1F", "CXCR3", "CCR4",
                "CCR6", "PTGER2", "RORA", "MAF", "DUSP4", "CD58", "FAS",
                "LMNA", "ARID5B", "TNFRSF4", "HOPX", "IL32",
                "LGALS3", "ITGB7_x", "PLS3", "TBX21_x", "CRIP2_x",
                "CAPG", "SYNE2", "ZEB2", "CTSH", "PRF1_x", "ID2", "PPP1R16B"]
add(MEMORY_GENES, {MEM4: 0.5, TREG: 0.5})

# CD4 memory (conventional) vs Treg: CD127 high, Th1/Th17/cytotoxic genes
add(["KLRB1", "CCL5", "GZMK", "GZMA", "CST7", "NKG7", "LYAR",
     "CCR6", "CXCR6", "DPP4", "ADAM19", "RORC", "IL17RE", "IFNG", "IL23R",
     "PTGDR2", "MYBL1", "ANXA1"],
    {MEM4: 0.5})

# Treg: tier 1 = core Treg program (high specificity within CD4 T cells)
add(["FOXP3", "IL2RA", "RTKN2"], {TREG: 1.6})
add(["CTLA4", "IKZF2", "LRRC32"], {TREG: 1.2})
add(["LAYN", "FCRL3", "TNFRSF18", "IKZF4", "CCR8", "MAGEH1", "ENTPD1",
     "HPGD", "TOX2", "BARX2", "PMCH", "UTS2", "F5", "IL1R1", "IL1R2",
     "CD177"],
    {TREG: 0.9})
# tier 2 = activation / effector-Treg genes shared with activated memory cells
add(["TIGIT", "TNFRSF9", "BATF", "DUSP4", "CTSC", "CORO1B", "TNFRSF1B",
     "CCR4", "TNFRSF4", "ICOS", "STAM", "NCF4", "MIR4435-1HG", "FANK1",
     "ZC3H12D", "CCR10"],
    {TREG: 0.4})
add(["IL7R"], {TREG: -0.8})
add(["HLA-DRB1", "HLA-DPA1", "HLA-DPB1"], {TREG: 0.3})

BIAS = {
    B: -3.0,
    MONO: -4.0,
    CD34: -3.0,
    NK: -3.0,
    MEM4: -0.5,
    NAI8: -0.8,
    NAI4: 0.0,
    TREG: -0.8,
}


RP_RE = re.compile(r"^RP[SL]\d+[AXY]?\d*$")
RP_W = {NAI4: 0.03, NAI8: 0.03, CD34: 0.03}
# expected sum of ln(1+CP10k) over RP genes in a T cell (~70 detected x ~3.7)
RP_S0 = 255.0


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    cidx = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for g, cw in MARKERS:
        if g.endswith("_x") or g not in idx:
            continue
        for c, w in cw.items():
            W0[cidx[c], idx[g]] += w
    # Naive T cells carry a larger share of ribosomal-protein transcripts than
    # memory/regulatory T cells: small weight on every cytosolic RP gene.
    for i, g in enumerate(features):
        if RP_RE.match(g):
            for c, w in RP_W.items():
                W0[cidx[c], i] += w
    for c, v in BIAS.items():
        b[cidx[c]] = v
    for c, w in RP_W.items():
        b[cidx[c]] -= w * RP_S0
    return {"W0": W0, "b": b}
