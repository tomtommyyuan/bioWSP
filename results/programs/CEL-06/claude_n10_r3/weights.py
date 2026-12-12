import numpy as np

# Hand-set marker-gene classifier for human pancreatic islet cell types (Baron et al. 2016, inDrop).
# Input x[g] = ln(1 + 1e4 * count / total).
#
# Linear part: each class gets a weighted mean of its own marker genes (scaled by K), and a smaller
# penalty from markers of other lineages.
# Hidden part: ReLU "gates" on the very abundant transcripts (hormones, acinar zymogens) that are
# also present as ambient RNA in every droplet; a threshold removes the ambient level so that only
# truly high expression votes.

MARKERS = {
    'alpha': [('IRX2', 1.5), ('ARX', 1.0), ('TTR', 1.0), ('GC', 1.5), ('LOXL4', 1.5), ('DPP4', 1.0),
              ('CRYBA2', 1.0), ('TM4SF4', 1.0), ('PCSK2', 0.7), ('FEV', 0.7), ('KCTD12', 0.5),
              ('PLCE1', 0.7)],
    'beta': [('IAPP', 1.5), ('HADH', 1.0), ('ADCYAP1', 1.5), ('NPTX2', 1.0), ('DLK1', 1.0),
             ('MAFA', 1.0), ('G6PC2', 1.0), ('ERO1B', 1.0), ('PCSK1', 0.7), ('SORL1', 0.5),
             ('PFKFB2', 0.5), ('CDKN1C', 0.5), ('NKX6-1', 0.7), ('PDX1', 0.5)],
    'delta': [('RBP4', 1.5), ('HHEX', 1.5), ('LEPR', 1.0), ('BCHE', 1.0),
              ('GHSR', 1.0), ('CASR', 0.7), ('LY6H', 0.7), ('UNC5B', 0.7), ('PCSK1', 0.4)],
    'gamma': [('SERTM1', 1.0), ('CARTPT', 1.0), ('AQP3', 1.0), ('ETV1', 1.0),
              ('MEIS2', 0.7), ('THSD7A', 0.7), ('ID4', 0.7), ('PTGFR', 0.7), ('SLITRK6', 0.7),
              ('SCGB2A1', 0.5)],
    'acinar': [('PRSS1', 1.0), ('CPA1', 1.0), ('CELA3A', 1.0), ('CTRB2', 1.0), ('PNLIP', 1.0),
               ('CPB1', 1.0), ('CEL', 1.0), ('PLA2G1B', 1.0), ('CLPS', 1.0), ('CTRC', 1.0),
               ('CPA2', 1.0), ('CELA3B', 1.0), ('CELA2A', 0.7), ('PNLIPRP1', 0.7), ('GP2', 0.7),
               ('SYCN', 0.7), ('CTRB1', 0.7), ('REG1B', 0.5), ('SERPINI2', 0.7), ('CUZD1', 0.7),
               ('KLK1', 0.5), ('AQP8', 0.5), ('RBPJL', 0.5), ('BHLHA15', 0.5), ('PRSS3', 0.5)],
    'ductal': [('KRT19', 1.5), ('KRT7', 1.5), ('SOX9', 1.0), ('CFTR', 1.0), ('ANXA4', 1.0),
               ('SPP1', 1.0), ('MMP7', 1.0), ('TFF1', 1.0), ('CFB', 1.0), ('LCN2', 0.7),
               ('SERPINA3', 0.7), ('KRT23', 0.7), ('AMBP', 0.7), ('CA2', 0.7), ('DEFB1', 0.7),
               ('CXCL17', 0.7), ('CLDN4', 1.0), ('MUC1', 0.7), ('TACSTD2', 1.0), ('SLC4A4', 0.7),
               ('HNF1B', 0.5), ('BICC1', 0.5), ('CD44', 0.5), ('ONECUT2', 0.3), ('TSPAN8', 0.5),
               ('LGALS4', 0.5), ('S100A6', 0.3)],
    'endothelial': [('PLVAP', 1.5), ('PECAM1', 1.5), ('VWF', 1.5), ('CD93', 1.0), ('ESM1', 1.0),
                    ('KDR', 1.0), ('FLT1', 1.0), ('SOX18', 1.0), ('CDH5', 1.5), ('CLDN5', 1.0),
                    ('EMCN', 1.0), ('ENG', 1.0), ('PODXL', 0.7), ('RAMP2', 1.0), ('EGFL7', 1.0),
                    ('TIE1', 0.7), ('TEK', 0.7), ('ROBO4', 0.7), ('CALCRL', 0.7), ('MMRN2', 0.7),
                    ('SOX17', 0.5), ('NOSTRIN', 0.5), ('GJA4', 0.5), ('ACKR1', 0.5), ('PLAT', 0.5)],
    'stellate': [('COL1A1', 1.5), ('COL1A2', 1.5), ('COL3A1', 1.5), ('PDGFRB', 1.5), ('SFRP2', 1.0),
                 ('LUM', 1.0), ('DCN', 1.0), ('RGS5', 1.0), ('FN1', 0.7), ('COL6A1', 0.7),
                 ('COL6A2', 0.7), ('COL6A3', 0.7), ('COL5A1', 0.7), ('THY1', 0.7), ('TAGLN', 1.0),
                 ('MYL9', 1.0), ('ACTA2', 1.0), ('PDGFRA', 0.7), ('INHBA', 0.5), ('FAP', 0.5),
                 ('PRRX1', 0.5), ('BGN', 1.0), ('POSTN', 0.7), ('NOTCH3', 0.7), ('CSPG4', 0.5),
                 ('HIGD1B', 0.5), ('KCNJ8', 0.5), ('NDUFA4L2', 0.5), ('PCOLCE', 0.5), ('CD248', 0.5)],
}

# Pan-endocrine genes: added equally to the four endocrine classes.
ENDOCRINE = [('CHGA', 1.0), ('CHGB', 1.0), ('SCG5', 1.0), ('PCSK1N', 1.0), ('SCG2', 0.7),
             ('PAX6', 0.5), ('ISL1', 0.5), ('NEUROD1', 0.5), ('INSM1', 0.5), ('RFX6', 0.5),
             ('SCGN', 0.5), ('UCHL1', 0.5), ('STMN2', 0.3)]

K = 3.0          # weight of a class's own marker mean
K_ENDO = 1.5     # weight of pan-endocrine mean
K_CROSS = 0.6    # penalty from other lineages' marker means

# Gated units: (genes, threshold on their weighted mean, {class: weight})
GATES = [
    ([('INS', 1.0)], 6.0, {'beta': 1.5}),
    # INS far above ambient level: a beta cell (or beta doublet), not a delta cell
    ([('INS', 1.0)], 6.5, {'delta': -1.5}),
    ([('GCG', 1.0)], 5.5, {'alpha': 1.5}),
    ([('SST', 1.0)], 5.5, {'delta': 2.2}),
    ([('PPY', 1.0)], 5.0, {'gamma': 2.0}),
    # PPY far above ambient: PP cell (which often co-express some GCG), not alpha
    ([('PPY', 1.0)], 6.0, {'alpha': -1.0}),
    ([('PRSS1', 1.0), ('CPA1', 1.0), ('CELA3A', 1.0), ('CTRB2', 1.0), ('PNLIP', 1.0), ('CPB1', 1.0),
      ('CEL', 1.0), ('CLPS', 1.0), ('PLA2G1B', 1.0), ('CTRB1', 1.0), ('CELA3B', 1.0), ('CPA2', 1.0)],
     4.5, {'acinar': 2.5}),
]

# Extra penalties: (class, lineage) -> weight on that lineage's marker mean.
# Ductal cells in islet preps carry acinar transcripts (ambient and acinar-ductal intermediates),
# so acinar must additionally be argued against by ductal-only markers.
EXTRA_CROSS = {('acinar', 'ductal'): 4.0}
# Endocrine cells do not express ductal, endothelial or stromal genes.
for _c in ['alpha', 'beta', 'delta', 'gamma']:
    for _l in ['ductal', 'endothelial', 'stellate']:
        EXTRA_CROSS[(_c, _l)] = 3.0

# Class-specific scale of the own-marker mean (default K). Acinar transcripts are abundant ambient RNA,
# so the acinar linear term is weaker and the gated unit carries more of the decision.
K_CLASS = {'acinar': 2.0}

BIAS = {'alpha': 0.0, 'beta': 0.0, 'delta': 0.0, 'gamma': 0.0,
        'acinar': 0.0, 'ductal': 0.3, 'endothelial': 1.0, 'stellate': 0.5}

ENDO_CLASSES = ['alpha', 'beta', 'delta', 'gamma']
# lineage groups for cross penalties (other-lineage markers penalize)
LINEAGE = {'alpha': 'endo', 'beta': 'endo', 'delta': 'endo', 'gamma': 'endo',
           'acinar': 'acinar', 'ductal': 'ductal', 'endothelial': 'endothelial', 'stellate': 'stellate'}


def _mean_vec(pairs, idx, n):
    v = np.zeros(n)
    pairs = [(g, w) for g, w in pairs if g in idx]
    tot = sum(w for _, w in pairs)
    for g, w in pairs:
        v[idx[g]] += w / tot
    return v


def build(features, classes):
    idx = {g: i for i, g in enumerate(features)}
    n = len(features)
    C = len(classes)
    W0 = np.zeros((C, n))
    b = np.zeros(C)

    mvec = {c: _mean_vec(MARKERS[c], idx, n) for c in MARKERS}
    endo = _mean_vec(ENDOCRINE, idx, n)
    endo_all = sum(mvec[c] for c in ENDO_CLASSES) / 4.0
    lineage_vec = {'endo': (endo + endo_all) / 2.0, 'acinar': mvec['acinar'], 'ductal': mvec['ductal'],
                   'endothelial': mvec['endothelial'], 'stellate': mvec['stellate']}

    for ci, c in enumerate(classes):
        W0[ci] += K_CLASS.get(c, K) * mvec[c]
        if c in ENDO_CLASSES:
            W0[ci] += K_ENDO * endo
        for lin, v in lineage_vec.items():
            if lin != LINEAGE[c]:
                W0[ci] -= K_CROSS * v
            W0[ci] -= EXTRA_CROSS.get((c, lin), 0.0) * v
        b[ci] = BIAS[c]

    H = len(GATES)
    W1 = np.zeros((H, n))
    b1 = np.zeros(H)
    W2 = np.zeros((C, H))
    for h, (genes, thr, outs) in enumerate(GATES):
        W1[h] = _mean_vec(genes, idx, n)
        b1[h] = -thr
        for c, w in outs.items():
            W2[classes.index(c), h] = w

    return {'W0': W0, 'b': b, 'W1': W1, 'b1': b1, 'W2': W2}
