import numpy as np


def build(features, classes):
    """Hand-written laminar marker scores; no learned parameters."""
    idx = {gene: i for i, gene in enumerate(features)}
    rows = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)

    def add(layer, weights):
        for gene, weight in weights.items():
            if gene in idx:
                W0[rows[layer], idx[gene]] += weight

    # The pial compartment is relatively neuron-poor and enriched for
    # astrocytic processes and RELN/NDNF-expressing superficial cells.
    add('L1', dict(RELN=0.8, NDNF=0.65, LAMP5=0.20, CXCL14=0.30,
                   AQP4=0.45, GFAP=0.45, GJA1=0.20, CLU=0.25,
                   SLC1A3=0.20, SPARCL1=0.15,
                   NRGN=-0.50, SLC17A7=-0.45, CAMK2A=-0.20,
                   SNAP25=-0.20, MBP=-0.15, PLP1=-0.15))
    add('L2', dict(LINC00507=0.20, CUX2=0.50, HPCAL1=1.05,
                   CALB1=0.20, CBLN2=0.15, CUX1=0.20,
                   CARTPT=-0.20, NEFH=-0.15,
                   RASGRF2=0.20, RELN=0.15, RORB=-0.15,
                   PCP4=-0.15, TLE4=-0.20))
    add('L3', dict(FREM3=0.90, CARTPT=1.30, LINC00507=0.35,
                   RASGRF2=0.50, CUX2=0.25,
                   SATB2=0.25, NEFH=0.15, NEFM=0.10,
                   CUX1=0.15, RORB=-0.10, DAB1=0.15,
                   TLE4=-0.20, FOXP2=-0.15))
    add('L4', dict(RORB=1.65, EYA4=0.45, CUX2=0.25, SCN4B=0.35,
                   CUX1=0.25,
                   PCP4=-0.10, TLE4=-0.25, FOXP2=-0.15))
    add('L5', dict(PCP4=1.20, BCL11B=0.50, FEZF2=0.65,
                   ETV1=0.35, CRYM=0.45, POU3F1=0.35,
                   RPRM=0.25, TOX=0.15, CUX2=-0.15,
                   SCN7A=0.40, PTPRO=0.40, TRPC3=0.30, CSN1S1=0.30,
                   HPCAL1=-0.20, CARTPT=-0.15,
                   TLE4=-0.15, FOXP2=-0.15, RORB=-0.15))
    add('L6', dict(TLE4=0.90, FOXP2=0.60, SYT6=0.60,
                   THEMIS=0.65, SEMA3E=0.50, TBR1=0.20,
                   NTNG2=0.10, CRYM=0.10, PCP4=0.20,
                   C1QL3=0.35, CRABP1=0.25, HTR2C=0.35,
                   EPHB6=0.25, SCUBE1=0.35,
                   KRT17=0.80, CTGF=0.20, NRGN=-0.15,
                   MBP=0.25, PLP1=0.15, MOBP=0.25,
                   CUX2=-0.25, RORB=-0.15))
    add('WM', dict(MBP=0.35, PLP1=0.35, MOBP=0.45,
                   MOG=0.20, MAG=0.20, CNP=0.15,
                   CLDN11=0.15, OPALIN=0.15, ERMN=0.15,
                   ASPA=0.15, MAL=0.15, NRGN=-0.50,
                   SLC17A7=-0.35, CAMK2A=-0.20,
                   SNAP25=-0.30, SYT1=-0.10))
    # Shared neuronal evidence separates cellular cortical laminae from
    # layer 1 and white matter without imposing a distinction among L2-L6.
    for layer in ('L2', 'L3', 'L4', 'L5', 'L6'):
        add(layer, dict(SLC17A7=0.12, CAMK2A=0.08, SNAP25=0.05,
                        MBP=-0.08, PLP1=-0.08, MOBP=-0.08))
    for layer in ('L2', 'L3', 'L4', 'L5'):
        add(layer, dict(NRGN=0.08))
    for layer, bias in dict(L1=2.1, L2=-0.65, L3=1.3, L4=1.25,
                            L5=0.4, L6=0.55, WM=2.1).items():
        b[rows[layer]] = bias

    # x - relu(x - t) caps a marker's contribution at t. In a mixed
    # Visium spot, concordance of several markers is more trustworthy
    # than an arbitrarily large contribution from one cell's transcript.
    caps = dict(HPCAL1=2.5, PCP4=3.0, CARTPT=3.5, RORB=3.0,
                FREM3=3.0, RASGRF2=2.5, CUX2=2.5, CUX1=2.5,
                LINC00507=2.5, CALB1=2.5, CBLN2=2.5,
                RELN=3.0, NDNF=2.5, CXCL14=2.5, LAMP5=2.5,
                BCL11B=2.5, FEZF2=2.5, ETV1=2.5, CRYM=3.0,
                POU3F1=2.5, RPRM=2.5, TOX=2.5, TLE4=2.5,
                FOXP2=2.5, SYT6=2.5, THEMIS=2.5, SEMA3E=2.5,
                TBR1=2.5, NTNG2=2.5, KRT17=2.5, CTGF=2.5,
                EYA4=2.5, SCN4B=2.5, PDYN=2.5, IL1RAPL2=2.5,
                SATB2=2.5, NEFH=3.0, NEFM=3.0, DAB1=2.5,
                LTK=2.5, CARM1P1=2.5, COL22A1=2.5, LINC01202=2.5,
                SCN7A=2.5, PTPRO=2.5, TRPC3=2.5, CSN1S1=2.5,
                C1QL3=2.5, CRABP1=2.5, HTR2C=2.5, EPHB6=2.5,
                SCUBE1=2.5)
    caps = [(idx[g], t) for g, t in caps.items() if g in idx]
    W1 = np.zeros((len(caps), len(features)), dtype=np.float32)
    b1 = np.zeros(len(caps), dtype=np.float32)
    W2 = np.zeros((len(classes), len(caps)), dtype=np.float32)
    for h, (gene_index, threshold) in enumerate(caps):
        W1[h, gene_index] = 1.0
        b1[h] = -threshold
        W2[:, h] = -W0[:, gene_index]

    return dict(W0=W0, b=b, W1=W1, b1=b1, W2=W2)
