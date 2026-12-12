import re

import numpy as np

# Hand-set marker-gene weights (log-normalized expression in, class logits out).
# Nothing here is fitted: every weight is a prior from immunology / PBMC scRNA-seq knowledge.

B_CELL = {
    'CD79A': 2.0, 'CD79B': 1.5, 'MS4A1': 2.0, 'CD19': 1.0, 'TCL1A': 1.0, 'VPREB3': 1.0,
    'BANK1': 1.0, 'CD22': 1.0, 'FCER2': 1.0, 'LINC00926': 1.0, 'FCRLA': 1.0, 'BLK': 1.0,
    'PAX5': 1.0, 'SPIB': 0.7, 'POU2AF1': 0.7, 'TNFRSF13C': 0.7, 'CD72': 0.5, 'HVCN1': 0.5,
    'CD74': 0.4, 'HLA-DRA': 0.4, 'HLA-DQA1': 0.5, 'HLA-DQB1': 0.5, 'HLA-DRB1': 0.3,
    'CD37': 0.4, 'MEF2C': 0.4, 'RALGPS2': 0.5, 'FCRL1': 0.7, 'FCRL2': 0.5, 'FCRL5': 0.5,
    'CD3D': -1.0, 'CD3E': -0.5, 'LYZ': -0.5,
    # B-lymphoid progenitor / HSPC genes argue against a mature B cell
    'CD34': -1.5, 'SPINK2': -1.0, 'PRSS57': -1.0, 'SOX4': -0.7, 'DNTT': -1.0, 'IGLL1': -1.0,
    'VPREB1': -1.0, 'STMN1': -0.5, 'CYTL1': -0.7,
}

MONO = {
    'LYZ': 1.5, 'S100A8': 1.5, 'S100A9': 1.5, 'CD14': 1.5, 'FCN1': 1.5, 'CST3': 1.0,
    'LGALS2': 1.0, 'CSTA': 1.0, 'S100A12': 1.0, 'VCAN': 1.0, 'MNDA': 1.0, 'CD68': 0.8,
    'AIF1': 0.6, 'LST1': 0.6, 'SERPINA1': 1.0, 'TYMP': 0.6, 'CEBPD': 0.6, 'FTL': 0.3,
    'MS4A6A': 1.0, 'CD36': 0.8, 'LGALS3': 0.4, 'CFD': 0.6, 'NPC2': 0.4, 'CTSS': 0.6,
    'CPVL': 0.6, 'LILRB2': 0.5, 'CSF1R': 0.5, 'MAFB': 0.6, 'KLF4': 0.4, 'FCER1G': 0.4,
    'TYROBP': 0.4, 'CEBPB': 0.4, 'FPR1': 0.6, 'CD163': 0.5,
    'CD3D': -1.0, 'CD3E': -0.5, 'CD79A': -1.0, 'MS4A1': -1.0, 'NKG7': -0.3,
    # progenitor genes argue against a mature monocyte
    'CD34': -1.5, 'SPINK2': -1.0, 'PRSS57': -1.0, 'SOX4': -0.7, 'MPO': -0.7, 'ELANE': -0.5,
    'AZU1': -0.5, 'STMN1': -0.5, 'CYTL1': -0.7, 'GATA2': -0.5,
}

CD34P = {
    'CD34': 2.5, 'PRSS57': 1.5, 'VPREB1': 0.7, 'SPINK2': 1.5, 'GATA2': 1.0, 'SOX4': 0.8, 'CRHBP': 1.0,
    'MYB': 0.7, 'CYTL1': 1.0, 'EGFL7': 1.0, 'NPR3': 0.7, 'KIT': 0.7, 'FLT3': 0.5,
    'AVP': 1.0, 'PROM1': 1.0, 'MLLT3': 0.5, 'HLF': 0.7, 'MEIS1': 0.7, 'ERG': 0.7,
    'STMN1': 0.6, 'TUBA1B': 0.2, 'MKI67': 0.3, 'TOP2A': 0.3, 'NPM1': 0.2,
    'IGLL1': 1.0, 'DNTT': 1.0, 'C1QTNF4': 0.7, 'CPA3': 0.7, 'GATA1': 0.5, 'MPO': 0.7,
    'ELANE': 0.5, 'AZU1': 0.5, 'PRTN3': 0.5, 'CTSG': 0.5, 'MS4A3': 0.5, 'KIAA0125': 0.5,
    'LAPTM4B': 0.7, 'CDK6': 0.7, 'BAALC': 0.7, 'HOXA9': 0.5, 'SMIM10': 0.3,
    'CD3D': -1.0, 'CD3E': -0.5, 'CD79A': -0.5, 'MS4A1': -0.5, 'S100A9': -0.3,
}

NK = {
    'NKG7': 1.0, 'GNLY': 1.5, 'GZMB': 1.0, 'PRF1': 1.0, 'KLRD1': 1.5, 'KLRF1': 1.5,
    'FGFBP2': 0.7, 'SPON2': 1.0, 'CST7': 0.7, 'GZMA': 0.5, 'FCGR3A': 1.0, 'NCAM1': 1.0,
    'CTSW': 0.5, 'TYROBP': 1.0, 'FCER1G': 1.0, 'XCL1': 0.7, 'XCL2': 0.7, 'HOPX': 0.5,
    'CLIC3': 0.7, 'AKR1C3': 1.0, 'SH2D1B': 1.0, 'KLRC1': 0.7, 'IL2RB': 0.7, 'NCR1': 1.0,
    'KIR2DL1': 0.5, 'KIR2DL3': 0.5, 'KIR2DL4': 0.5, 'KIR3DL1': 0.5, 'KIR3DL2': 0.5,
    'CD3D': -1.5, 'CD3E': -1.0, 'CD3G': -1.0, 'CD8B': -1.0, 'CD5': -1.0, 'CD6': -0.5,
    'CD28': -1.0, 'TRAT1': -0.7, 'LEF1': -0.5, 'IL7R': -0.5, 'CD4': -0.5, 'CD40LG': -0.5,
    'LYZ': -0.5, 'S100A9': -0.5,
}

# shared by all four T-cell classes
T_COMMON = {
    'CD3D': 1.0, 'CD3E': 1.0, 'CD3G': 1.0, 'CD5': 0.7, 'CD6': 0.7, 'CD28': 0.7,
    'TRAT1': 0.6, 'LCK': 0.3, 'BCL11B': 0.6, 'CD2': 0.3, 'CD27': 0.3,
    'LYZ': -0.5, 'S100A9': -0.3, 'CD79A': -0.5, 'MS4A1': -0.5, 'CD34': -0.5,
    'GNLY': -0.4, 'KLRF1': -0.5, 'FCER1G': -0.4, 'TYROBP': -0.4,
}

CD4_COMMON = {'CD4': 1.0, 'CD40LG': 0.8, 'CD8A': -2.0, 'CD8B': -2.0}

# naive T-cell program, shared by CD4 naive and CD8 naive
NAIVE = {
    'CCR7': 1.0, 'SELL': 0.7, 'LEF1': 0.7, 'TCF7': 0.3, 'NOSIP': 0.6, 'LDHB': 0.4,
    'PIK3IP1': 0.5, 'SATB1': 0.3, 'PRKCQ-AS1': 0.4, 'LRRN3': 0.4,
    'ANXA1': -0.7, 'S100A4': -0.7, 'IL32': -0.3, 'KLRB1': -0.6, 'GZMK': -0.5,
    'CCL5': -0.5, 'FOXP3': -1.0, 'IL2RA': -0.7, 'CTLA4': -0.5, 'TIGIT': -0.5,
    'S100A11': -0.3, 'LGALS1': -0.3, 'VIM': -0.2, 'RTKN2': -0.5,
}

CD8N = {
    'CD8A': 2.0, 'CD8B': 2.5, 'NELL2': 0.8, 'CD248': 0.5, 'S100B': 0.3,
    'CD4': -1.0, 'CD40LG': -0.8,
}

CD4N = {
    'MAL': 0.4, 'FHIT': 0.5, 'TSHZ2': 0.3,
}

# antigen-experienced (non-naive) CD4 program, shared by memory T and Treg
NONNAIVE = {
    'S100A4': 0.8, 'ANXA1': 0.6, 'IL32': 0.4, 'LGALS1': 0.5, 'S100A11': 0.5,
    'S100A6': 0.3, 'VIM': 0.3, 'CRIP1': 0.3, 'AHNAK': 0.4, 'ITGB1': 0.5, 'LMNA': 0.3,
    'ANXA2': 0.4, 'CCR7': -0.2,
}

CD4M = {
    'KLRB1': 1.0, 'GZMK': 0.7, 'CCL5': 0.5, 'IL7R': 0.8, 'CCR6': 0.3, 'CXCR6': 0.4,
    'GPR183': 0.3, 'MAF': 0.2, 'ANXA1': 0.3, 'GZMA': 0.3,
    'FOXP3': -1.0, 'IL2RA': -0.4, 'CTLA4': -0.4, 'RTKN2': -0.6,
    'LRRC32': -0.4, 'IKZF2': -0.4, 'TIGIT': -0.2,
}

TREG = {
    'FOXP3': 2.5, 'IL2RA': 1.5, 'CTLA4': 1.2, 'TIGIT': 1.0, 'IKZF2': 1.2, 'RTKN2': 1.5,
    'LRRC32': 1.0, 'FCRL3': 0.8, 'BATF': 0.5, 'TNFRSF4': 0.7, 'TNFRSF18': 0.7,
    'ICOS': 0.5, 'CCR4': 0.5, 'DUSP4': 0.5, 'LAYN': 0.5,
    'ENTPD1': 0.3, 'HLA-DRA': 0.2,
    'IL7R': -0.8, 'KLRB1': -0.4, 'GZMK': -0.6, 'CCL5': -0.5,
}


def _merge(*ds):
    out = {}
    for d in ds:
        for g, w in d.items():
            out[g] = out.get(g, 0.0) + w
    return out


CLASS_WEIGHTS = {
    'B_cell': B_CELL,
    'CD14_monocyte': MONO,
    'CD34_progenitor': CD34P,
    'NK_cell': NK,
    'CD4_memory_T': _merge(T_COMMON, CD4_COMMON, NONNAIVE, CD4M),
    'CD8_naive_T': _merge(T_COMMON, NAIVE, CD8N),
    'CD4_naive_T': _merge(T_COMMON, CD4_COMMON, NAIVE, CD4N),
    'Treg': _merge(T_COMMON, CD4_COMMON, NONNAIVE, TREG),
}

BIAS = {
    'B_cell': 0.0, 'CD14_monocyte': 0.0, 'CD34_progenitor': 0.0, 'NK_cell': 0.0,
    # CD8A/CD8B are detected in most but not all CD8 cells, so a T cell with no CD8
    # transcript leans CD4: small prior in favour of CD4 naive over CD8 naive.
    'CD4_memory_T': -0.3, 'CD8_naive_T': 0.0, 'CD4_naive_T': 0.6, 'Treg': 0.5,
}

# Naive T cells carry a larger share of ribosomal-protein transcripts than
# antigen-experienced T cells; a small per-gene weight on RPL*/RPS* adds that signal.
RIBO_NAIVE_W = 0.0  # disabled: needs an offset (~ -w * 275) that can't be set without data


_RIBO_RE = re.compile(r'^(RP[LS]\d+[AXY]?\d?|RPLP[012]|RPSA)$')


def _is_ribo(g):
    return _RIBO_RE.match(g) is not None


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    for k, c in enumerate(classes):
        for g, w in CLASS_WEIGHTS[c].items():
            if g in idx:
                W0[k, idx[g]] += w
        b[k] = BIAS[c]
        if c in ('CD4_naive_T', 'CD8_naive_T'):
            for i, g in enumerate(features):
                if _is_ribo(g):
                    W0[k, i] += RIBO_NAIVE_W
    return {'W0': W0, 'b': b}
