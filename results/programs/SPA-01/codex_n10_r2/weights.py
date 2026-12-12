"""Hand-specified cortical laminar marker model; no learned parameters."""

import numpy as np


def build(features, classes):
    """Build fixed biological marker scores in the supplied gene/class order."""
    idx = {g: i for i, g in enumerate(features)}
    ci = {c: i for i, c in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(c, genes, scale=1.0):
        for gene, value in genes.items():
            if gene in idx:
                W0[ci[c], idx[gene]] += scale * value

    # Molecular layer: sparse excitatory somata, superficial astroglia,
    # reelin-positive neurons, and a small contribution from the pial boundary.
    add('L1', {'RELN': 1.0, 'NDNF': 0.65, 'LAMP5': 0.25,
               'GFAP': 0.65, 'AQP4': 0.55, 'GJA1': 0.25,
               'SLC1A3': 0.3, 'ALDH1L1': 0.2, 'CLU': 0.25,
               'SPARCL1': 0.25, 'ID3': 0.35, 'CD44': 0.3,
               'COL1A1': 0.25, 'COL3A1': 0.25, 'LUM': 0.2,
               'SLC17A7': -0.65, 'CAMK2A': -0.4, 'NRGN': -0.25,
               'NEFM': -0.3, 'NEFH': -0.25, 'PCP4': -0.35,
               'MBP': -0.35, 'PLP1': -0.3, 'MOBP': -0.35})
    b[ci['L1']] = 1.2

    # Upper intratelencephalic neurons. L2 emphasizes small superficial
    # pyramids; L3 adds FREM3 and the neurofilament-rich larger pyramids.
    add('L2', {'CUX2': 0.75, 'LINC00507': 0.9, 'CBLN2': 0.8,
               'CALB1': 0.65, 'CALB2': 0.35, 'HPCAL1': 1.0,
               'LAMP5': 0.4, 'CUX1': 0.3, 'RASGRF2': 0.4,
               'RELN': 0.25, 'FREM3': 0.2, 'PCP4': -0.5,
               'LTK': 0.75, 'GLRA3': 0.5, 'COL5A2': 0.4,
               'RORB': -0.25, 'CRYM': -0.25, 'NEFH': -0.15})
    b[ci['L2']] = -0.8
    add('L3', {'CUX2': 0.6, 'LINC00507': 0.65, 'FREM3': 1.0,
               'CBLN2': 0.3, 'RASGRF2': 0.55, 'NEFH': 0.45,
               'NEFM': 0.25, 'VGF': 0.15, 'SLC17A7': 0.15,
               'CUX1': 0.25, 'NRN1': 0.15, 'CARTPT': 0.9, 'PCP4': -0.6,
               'RELN': -0.25, 'TLE4': -0.3, 'FOXP2': -0.3})
    b[ci['L3']] = 0.8

    # Granular and neighboring RORB-positive middle-layer neurons.
    add('L4', {'RORB': 2.8, 'SCN4B': 0.3, 'TRABD2A': 0.8,
               'CUX2': 0.4, 'PCDH8': 0.2, 'KCNH5': 0.3,
               'CARM1P1': 0.6, 'EYA4': 0.7, 'FOLH1': 0.4,
               'PVALB': 0.6, 'SYT2': 0.3, 'KCNC1': 0.25,
               'GAD1': -0.15,
               'SLC17A7': 0.2, 'PCP4': -0.6, 'FEZF2': -0.45,
               'TLE4': -0.45, 'FOXP2': -0.4,
               'RELN': -0.35, 'LINC00507': -0.15})
    b[ci['L4']] = 0.6

    # Deep projection neurons: PCP4 is an especially useful layer-5 marker
    # in this assay; transcription factors and CRYM supply supporting votes.
    add('L5', {'PCP4': 1.6, 'BCL11B': 0.8, 'FEZF2': 1.1,
               'ETV1': 0.55, 'RPRM': 0.5, 'CRYM': 0.55,
               'POU3F1': 0.4, 'HTR2A': 0.3, 'NEFH': 0.2, 'RBP4': 0.45,
               'CUX2': -0.35, 'LINC00507': -0.4,
               'TLE4': -0.35, 'FOXP2': -0.35, 'SYT6': -0.25})
    b[ci['L5']] = -0.5
    add('L6', {'TLE4': 1.1, 'FOXP2': 1.05, 'TBR1': 0.65,
               'SYT6': 0.95, 'SULF2': 0.5, 'CRYM': 0.35,
               'THEMIS': 0.65, 'NTNG2': 0.35, 'NR4A2': 0.7,
               'CTGF': 0.4, 'KCNK2': 0.35, 'PCP4': 0.15,
               'OPRK1': 0.7, 'SEMA3E': 0.5, 'GABRA5': 0.15,
               'TSHZ2': 0.25, 'KRT17': 0.8, 'SLC17A6': 0.5,
               'CUX2': -0.45, 'LINC00507': -0.5,
               'CBLN2': -0.2, 'RORB': -0.3})
    b[ci['L6']] = -0.5

    # Myelin versus neuronal somata distinguishes white matter from cortex.
    myelin = {'MBP': 0.7, 'PLP1': 0.65, 'MOBP': 0.65,
              'MOG': 0.4, 'MAG': 0.35, 'CLDN11': 0.4,
              'CNP': 0.25, 'MAL': 0.3, 'OPALIN': 0.3}
    add('WM', myelin)
    add('WM', {'SLC17A7': -0.7, 'CAMK2A': -0.5,
               'SNAP25': -0.35, 'SYT1': -0.25, 'NRGN': -0.3,
               'PCP4': -0.25, 'GFAP': -0.15})
    b[ci['WM']] = 0.0

    # A glial or myelin-rich spot should need additional positive evidence
    # before it is assigned to an excitatory-neuron-dominated layer.
    for c in ('L2', 'L3', 'L4', 'L5', 'L6'):
        add(c, {'SNAP25': 0.2, 'SYT1': 0.2, 'SLC17A7': 0.15})
        add(c, {'GFAP': -0.2, 'AQP4': -0.15})
        add(c, myelin, -0.12 if c == 'L6' else -0.25)

    # Bound individual marker votes so an unusually high transcript count
    # or one interneuron does not overwhelm the other evidence in a spot.
    # x - relu(x - t) = min(x, t) for the nonnegative supplied input.
    capped = '''RELN NDNF LAMP5 GFAP AQP4 GJA1 CLU ID3 CD44
    COL1A1 COL3A1 LUM CUX2 LINC00507 CBLN2 CALB1 CALB2 HPCAL1
    CUX1 RASGRF2 FREM3 RORB SCN4B TRABD2A PCDH8 KCNH5 PCP4
    BCL11B FEZF2 ETV1 RPRM CRYM POU3F1 HTR2A TLE4 FOXP2 TBR1
    SYT6 SULF2 THEMIS NTNG2 NR4A2 CTGF KCNK2 NEFH NEFM VGF NRN1
    OPRK1 SEMA3E GABRA5 TSHZ2 LTK GLRA3 COL5A2 CARTPT RBP4 KRT17
    EYA4 PVALB SYT2 KCNC1'''.split()
    capped = [g for g in capped if g in idx]
    H = len(capped) + 2
    W1 = np.zeros((H, len(features)), dtype=np.float32)
    b1 = np.full(H, -3.0, dtype=np.float32)
    W2 = np.zeros((len(classes), H), dtype=np.float32)
    # Abundant anatomical markers need wider ranges than sparse transcription
    # factors; otherwise their strongest laminar expression is discarded.
    cap_limits = {'PCP4': 5.0, 'HPCAL1': 4.5, 'NEFH': 4.5,
                  'NEFM': 4.0, 'CARTPT': 4.0, 'RELN': 4.0,
                  'GFAP': 4.5, 'AQP4': 4.0, 'LAMP5': 3.5,
                  'CUX2': 3.5, 'RORB': 4.0}
    for h, gene in enumerate(capped):
        W1[h, idx[gene]] = 1.0
        W2[:, h] = -W0[:, idx[gene]]
        b1[h] = -cap_limits.get(gene, 3.0)
    # Intermediate myelin is supporting evidence for layer 6. Saturating
    # this vote leaves heavily myelinated white matter its own strong score.
    for h, threshold, sign in ((H - 2, 4.5, 1.0), (H - 1, 6.5, -1.0)):
        for gene, value in myelin.items():
            if gene in idx:
                W1[h, idx[gene]] = value
        b1[h] = -threshold
        W2[ci['L6'], h] = sign
    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
