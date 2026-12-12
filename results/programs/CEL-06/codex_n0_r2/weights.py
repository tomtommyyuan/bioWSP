import numpy as np


def build(features, classes):
    """Construct a fixed, marker-based classifier; no data or fitting is used.

    Inputs are log1p counts per 10,000. Hidden units implement expression
    thresholds, upper bounds on marker contributions, and an endocrine
    identity check. All biological choices and coefficients are explicit.
    """
    expected = {
        'alpha', 'beta', 'delta', 'gamma',
        'acinar', 'ductal', 'endothelial', 'stellate',
    }
    if len(classes) != len(expected) or set(classes) != expected:
        raise ValueError('Expected the eight pancreatic cell classes.')
    idx = {gene: i for i, gene in enumerate(features)}
    if len(idx) != len(features):
        raise ValueError('Feature names must be unique.')
    ci = {name: i for i, name in enumerate(classes)}
    w0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    bias = np.zeros(len(classes), dtype=np.float32)
    hidden_rows, hidden_biases, output_columns = [], [], []

    def gene_vector(markers):
        vector = np.zeros(len(features), dtype=np.float32)
        for gene, weight in markers.items():
            if gene in idx:
                vector[idx[gene]] += weight
        return vector

    def output_vector(targets):
        vector = np.zeros(len(classes), dtype=np.float32)
        for name, weight in targets.items():
            vector[ci[name]] = weight
        return vector

    def add_linear(vector, targets):
        for name, weight in targets.items():
            w0[ci[name]] += weight * vector

    def add_relu(vector, intercept, targets):
        hidden_rows.append(vector.copy())
        hidden_biases.append(intercept)
        output_columns.append(output_vector(targets))

    def capped_panel(markers, targets, ceiling):
        # For nonnegative input: min(panel score, ceiling).
        vector = gene_vector(markers)
        add_linear(vector, targets)
        add_relu(vector, -ceiling, {c: -v for c, v in targets.items()})
        return vector

    def expression_window(gene, cell_class, gain, floor, ceiling):
        # gain * [relu(x - floor) - relu(x - ceiling)].
        # Suppress low-level ambient RNA; bound any single abundant transcript.
        vector = gene_vector({gene: 1.0})
        add_relu(vector, -floor, {cell_class: gain})
        add_relu(vector, -ceiling, {cell_class: -gain})

    def capped_gene(gene, cell_class, gain, ceiling):
        capped_panel({gene: 1.0}, {cell_class: gain}, ceiling)

    # Hormones carry the strongest endocrine subtype evidence. INS receives
    # the highest floor because it is especially abundant in ambient RNA.
    # Lower floors retain sensitivity to the less common SST/PPY populations.
    for gene, name, gain, floor, ceiling in (
        ('GCG', 'alpha', 3.0, 2.5, 8.5),
        ('INS', 'beta', 3.2, 3.5, 8.8),
        ('SST', 'delta', 3.2, 2.0, 8.0),
        ('PPY', 'gamma', 3.4, 1.5, 7.5),
        ('IAPP', 'beta', 1.0, 1.0, 5.0),
        ('PYY', 'gamma', 1.0, 1.0, 5.0),
    ):
        expression_window(gene, name, gain, floor, ceiling)

    endocrine_targets = {c: 1.0 for c in ('alpha', 'beta', 'delta', 'gamma')}
    endocrine = capped_panel({
        'CHGA': 0.20, 'CHGB': 0.20, 'SCG3': 0.14, 'SCG5': 0.10,
        'PCSK2': 0.12, 'CPE': 0.08, 'NEUROD1': 0.14, 'PAX6': 0.12,
        'ISL1': 0.12, 'SYP': 0.10, 'PCSK1N': 0.10, 'PTPRN': 0.08,
        'SNAP25': 0.14, 'SYT1': 0.08,
    }, endocrine_targets, 5.0)
    # A small penalty when secretory/neuroendocrine identity is absent helps
    # distinguish endocrine cells from other cells carrying hormone RNA.
    add_relu(-endocrine, 1.5, {c: -2.0 for c in endocrine_targets})

    # Secondary subtype evidence is bounded, so broadly shared genes cannot
    # displace a convincing primary hormone merely by being numerous.
    capped_panel({
        'ARX': 0.80, 'MAFB': 0.55, 'IRX2': 0.65, 'IRX1': 0.35,
        'TTR': 0.25, 'GC': 0.35, 'SLC7A2': 0.20, 'CRYBA2': 0.20,
        'LOXL4': 0.20, 'DPP4': 0.15,
    }, {'alpha': 1.0}, 6.0)
    capped_panel({
        'G6PC2': 0.70, 'PCSK1': 0.45, 'ERO1B': 0.50, 'SLC30A8': 0.25,
        'PDX1': 0.40, 'NKX6-1': 0.65, 'MAFA': 0.45, 'NPTX2': 0.20,
        'ADCYAP1': 0.15, 'DLK1': 0.15, 'SLC2A2': 0.20,
        'HADH': 0.10, 'ABCC8': 0.10,
    }, {'beta': 1.0}, 6.0)
    capped_panel({
        'HHEX': 0.90, 'GHSR': 0.75, 'LEPR': 0.50, 'RBP4': 0.35,
        'GABRG2': 0.40, 'BCHE': 0.35, 'MS4A8': 0.30,
    }, {'delta': 1.0}, 5.0)
    capped_panel({
        'CARTPT': 0.55, 'ETV1': 0.45, 'ID4': 0.35, 'FXYD2': 0.15,
        'AQP3': 0.15, 'SLC6A4': 0.25, 'SCG2': 0.08,
    }, {'gamma': 1.0}, 4.0)

    # A coherent digestive-enzyme program identifies acinar cells. Individually
    # thresholded enzymes make scattered extracellular transcripts less useful.
    for gene, gain, floor, ceiling in (
        ('PRSS1', 0.55, 2.3, 7.3),
        ('PRSS2', 0.55, 2.3, 7.3),
        ('CPA1', 0.65, 2.0, 7.0),
        ('CPA2', 0.45, 1.5, 6.5),
        ('CPB1', 0.55, 2.0, 7.0),
        ('CTRB1', 0.45, 1.5, 6.5),
        ('CTRB2', 0.45, 1.5, 6.5),
        ('CELA3A', 0.50, 2.0, 7.0),
        ('CELA3B', 0.50, 2.0, 7.0),
        ('PNLIP', 0.60, 1.5, 6.5),
        ('CLPS', 0.50, 1.5, 6.5),
        ('CEL', 0.40, 1.5, 6.5),
    ):
        expression_window(gene, 'acinar', gain, floor, ceiling)
    capped_panel({
        'RBPJL': 0.80, 'BHLHA15': 0.65, 'PTF1A': 0.60, 'GP2': 0.45,
        'SYCN': 0.60, 'CUZD1': 0.40, 'CELA2A': 0.20, 'CELA2B': 0.15,
        'CTRL': 0.20, 'AMY2A': 0.12, 'AMY2B': 0.12, 'PNLIPRP1': 0.08,
        'PNLIPRP2': 0.20, 'PLA2G1B': 0.12, 'ERP27': 0.20,
        'REG1A': 0.06, 'REG1B': 0.06, 'SPINK1': 0.08,
    }, {'acinar': 1.0}, 6.0)

    # Ductal keratins, transporters and epithelial differentiation markers.
    # Generic epithelial genes KRT8/KRT18/EPCAM are deliberately not used.
    for gene, gain, ceiling in (
        ('KRT19', 1.00, 5.0), ('KRT7', 0.95, 5.0),
        ('SPP1', 0.60, 5.0), ('ANXA4', 0.45, 5.0),
    ):
        capped_gene(gene, 'ductal', gain, ceiling)
    add_linear(gene_vector({
        'CFTR': 0.80, 'MUC1': 0.55, 'SOX9': 0.60, 'HNF1B': 0.45,
        'SLC4A4': 0.50, 'CLDN4': 0.45, 'CLDN10': 0.50, 'KRT17': 0.40,
        'KRT23': 0.30, 'KRT15': 0.25, 'KRT80': 0.20, 'SLC26A6': 0.30,
        'KLF5': 0.25, 'CD24': 0.20, 'TACSTD2': 0.30, 'DCDC2': 0.30,
        'LGALS3': 0.20, 'WFDC2': 0.25, 'DMBT1': 0.20, 'TFF1': 0.15,
        'TFF2': 0.20, 'MUC4': 0.20, 'MUC6': 0.20, 'CLDN7': 0.18,
        'SERPINA1': 0.08,
    }), {'ductal': 1.0})

    # Vascular endothelial junctions and receptors supply independent evidence
    # beyond VWF; shared vascular/matrix genes receive only small weights.
    for gene, gain, ceiling in (
        ('VWF', 1.00, 5.5), ('PECAM1', 1.00, 5.0),
        ('PLVAP', 0.70, 5.0), ('CLDN5', 0.90, 5.0),
    ):
        capped_gene(gene, 'endothelial', gain, ceiling)
    add_linear(gene_vector({
        'CDH5': 0.85, 'ESAM': 0.65, 'KDR': 0.65, 'FLT1': 0.50,
        'EMCN': 0.55, 'EGFL7': 0.55, 'RAMP2': 0.40, 'PTPRB': 0.45,
        'ROBO4': 0.45, 'CLEC14A': 0.40, 'ECSCR': 0.40, 'TEK': 0.35,
        'TIE1': 0.35, 'ENG': 0.25, 'ADGRL4': 0.40, 'SOX17': 0.30,
        'SOX18': 0.25, 'CD34': 0.25, 'RAMP3': 0.20, 'GNG11': 0.20,
        'RGCC': 0.15, 'EPAS1': 0.10, 'AQP1': 0.10,
    }), {'endothelial': 1.0})

    # Stellate identity spans matrix-producing activated cells and retinoid/
    # lipid-associated quiescent cells, with modest contractile-cell support.
    for gene, gain, ceiling in (
        ('DCN', 0.90, 5.0), ('LUM', 0.80, 5.0),
        ('COL1A1', 0.65, 5.5), ('COL1A2', 0.65, 5.5),
        ('COL3A1', 0.65, 5.5), ('RBP1', 0.60, 5.0),
    ):
        capped_gene(gene, 'stellate', gain, ceiling)
    add_linear(gene_vector({
        'COL6A1': 0.50, 'COL6A2': 0.50, 'COL6A3': 0.45,
        'COL5A1': 0.25, 'COL5A2': 0.25, 'PDGFRA': 0.65, 'PDGFRB': 0.45,
        'CFD': 0.50, 'C7': 0.40, 'PTGDS': 0.25, 'FBLN1': 0.40,
        'FBLN2': 0.25, 'DPT': 0.50, 'COL14A1': 0.45, 'COL15A1': 0.30,
        'SPARC': 0.25, 'MMP2': 0.30, 'SFRP2': 0.35, 'CXCL12': 0.25,
        'COL12A1': 0.30, 'CTHRC1': 0.25, 'POSTN': 0.25, 'PRRX1': 0.40,
        'AEBP1': 0.25, 'RGS5': 0.40, 'DES': 0.25, 'ACTA2': 0.25,
        'TAGLN': 0.25, 'NOTCH3': 0.30, 'CSPG4': 0.25, 'ADIRF': 0.25,
        'FN1': 0.12, 'TIMP2': 0.12, 'MYL9': 0.12, 'CALD1': 0.08,
    }), {'stellate': 1.0})

    if not 1 <= len(hidden_rows) <= 64:
        raise ValueError('Hidden layer exceeds the model specification.')
    return {
        'W0': w0,
        'b': bias,
        'W1': np.stack(hidden_rows),
        'b1': np.asarray(hidden_biases, dtype=np.float32),
        'W2': np.stack(output_columns, axis=1),
    }
