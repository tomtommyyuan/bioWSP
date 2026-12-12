import numpy as np


def build(features, classes):
    """Hand-specified lineage markers; no learned parameters or external inputs.

    Inputs are log1p transcripts per 10,000. Abundant endocrine hormones get
    a background threshold because extracellular hormone RNA can occur in
    other droplets. Lower-abundance lineage markers provide independent
    support and make the rule less sensitive to individual gene dropout.
    """
    gi = {gene: i for i, gene in enumerate(features)}
    ci = {name: i for i, name in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)
    hidden_rows, hidden_bias, hidden_outputs = [], [], []

    def add(cell_type, markers):
        for gene, weight in markers.items():
            if gene in gi:
                W0[ci[cell_type], gi[gene]] += weight

    def hinge(cell_type, gene, threshold, weight):
        row = np.zeros(len(features), dtype=np.float32)
        if gene in gi:
            row[gi[gene]] = 1.0
        out = np.zeros(len(classes), dtype=np.float32)
        out[ci[cell_type]] = weight
        hidden_rows.append(row)
        hidden_bias.append(-threshold)
        hidden_outputs.append(out)

    # Endocrine identity is supported by dense-core granule machinery.
    endocrine = {
        'CHGA': 0.16, 'CHGB': 0.16, 'SCG5': 0.12, 'SCG3': 0.10,
        'CPE': 0.12, 'PCSK2': 0.10, 'NEUROD1': 0.12, 'ISL1': 0.10,
        'PAX6': 0.10, 'PTPRN': 0.10,
    }
    for name in ('alpha', 'beta', 'delta', 'gamma'):
        add(name, endocrine)
        b[ci[name]] = -1.0

    # A small linear component retains information below the ambient cutoff.
    for name, gene, threshold in (
        ('alpha', 'GCG', 2.5), ('beta', 'INS', 3.5),
        ('delta', 'SST', 3.0), ('gamma', 'PPY', 1.5),
    ):
        add(name, {gene: 0.20})
        hinge(name, gene, threshold, 3.20 if name == 'gamma' else 2.70)

    add('alpha', {
        'TTR': 0.60, 'GC': 0.65, 'IRX2': 0.65, 'ARX': 0.40,
        'MAFB': 0.25, 'CRYBA2': 0.25, 'LOXL4': 0.25, 'DPP4': 0.15,
        'SLC38A4': 0.20,
    })
    add('beta', {
        'IAPP': 1.25, 'G6PC2': 1.00, 'PCSK1': 0.65, 'ERO1B': 0.55,
        'SLC30A8': 0.25, 'PDX1': 0.30, 'NKX6-1': 0.40, 'MAFA': 0.35,
        'DLK1': 0.25, 'NPTX2': 0.20, 'HADH': 0.15, 'FFAR1': 0.20,
    })
    add('delta', {
        'HHEX': 0.70, 'RBP4': 0.50, 'GHSR': 0.50, 'LEPR': 0.35,
        'BCHE': 0.30,
    })
    add('gamma', {'PYY': 0.65, 'ETV1': 0.50, 'FAP': 0.30})

    # Exocrine digestive enzymes: multiple independent family members.
    b[ci['acinar']] = -2.0
    add('acinar', {
        'PRSS1': 0.60, 'PRSS2': 0.60, 'CPA1': 0.65, 'CPA2': 0.45,
        'CPB1': 0.50, 'CTRB1': 0.40, 'CTRB2': 0.40, 'CTRC': 0.40,
        'CELA2A': 0.40, 'CELA2B': 0.25, 'CELA3A': 0.40, 'CELA3B': 0.40,
        'AMY2A': 0.40, 'AMY2B': 0.30, 'PNLIP': 0.55, 'PNLIPRP1': 0.30,
        'CLPS': 0.40, 'CEL': 0.30, 'PLA2G1B': 0.35, 'SYCN': 0.50,
        'GP2': 0.35, 'RBPJL': 0.55, 'BHLHA15': 0.50, 'PTF1A': 0.40,
        'REG1A': 0.12, 'REG1B': 0.12,
    })

    # Duct epithelium: keratins, junctions, transport, and ductal regulators.
    b[ci['ductal']] = -2.0
    add('ductal', {
        'KRT19': 0.90, 'KRT7': 0.75, 'CFTR': 0.70, 'SPP1': 0.55,
        'KRT23': 0.45, 'KRT17': 0.35, 'MUC1': 0.40, 'MUC13': 0.35,
        'ANXA4': 0.40, 'SOX9': 0.50, 'HNF1B': 0.40, 'KLF5': 0.25,
        'CLDN4': 0.40, 'CLDN7': 0.25, 'CLDN10': 0.30, 'TACSTD2': 0.40,
        'SLC4A4': 0.30, 'SLC34A2': 0.30, 'SLC26A9': 0.35,
        'WFDC2': 0.30, 'TFF1': 0.25, 'TFF2': 0.20, 'TFF3': 0.25,
        'KRT8': 0.10, 'KRT18': 0.10, 'EPCAM': 0.15,
        'PIGR': 0.40, 'LCN2': 0.30, 'SLPI': 0.25, 'S100P': 0.35,
        'CLDN3': 0.30, 'LGALS3': 0.25, 'CD24': 0.25,
    })

    # Vascular endothelium: adhesion, vessel identity, and fenestration.
    b[ci['endothelial']] = -2.0
    add('endothelial', {
        'VWF': 1.00, 'PECAM1': 0.90, 'CDH5': 0.90, 'KDR': 0.65,
        'FLT1': 0.55, 'ESAM': 0.55, 'EMCN': 0.55, 'PLVAP': 0.70,
        'RAMP2': 0.60, 'EGFL7': 0.60, 'CLEC14A': 0.60, 'ROBO4': 0.55,
        'ENG': 0.30, 'ADGRL4': 0.45, 'ERG': 0.40, 'SOX17': 0.30,
        'GNG11': 0.35, 'CD34': 0.35, 'RGCC': 0.30, 'EPAS1': 0.25,
        'PTPRB': 0.70, 'MMRN2': 0.50, 'F8': 0.50, 'CA4': 0.40,
    })
    add('endothelial', {'PECAM1': 0.40, 'CDH5': 0.40, 'CLEC14A': 0.30})
    add('endothelial', {'CLDN5': 1.20, 'TIE1': 0.80, 'TEK': 0.80,
                        'SOX18': 0.40})

    # Both matrix-producing activated and retinoid-storing/quiescent stroma.
    b[ci['stellate']] = -2.0
    add('stellate', {
        'COL1A1': 0.65, 'COL1A2': 0.65, 'COL3A1': 0.65,
        'COL6A1': 0.35, 'COL6A2': 0.35, 'COL6A3': 0.40,
        'DCN': 0.80, 'LUM': 0.80, 'PDGFRA': 0.55, 'PDGFRB': 0.60,
        'RBP1': 0.55, 'LRAT': 0.60, 'CYGB': 0.50, 'RGS5': 0.60,
        'ACTA2': 0.35, 'TAGLN': 0.35, 'DES': 0.35, 'CSPG4': 0.40,
        'C7': 0.25, 'CFD': 0.25, 'C1R': 0.20, 'C1S': 0.20,
        'APOD': 0.35, 'COL14A1': 0.45, 'COL15A1': 0.30,
        'DPT': 0.55, 'FBLN1': 0.35, 'FBLN2': 0.35, 'SPARC': 0.15,
        'ISLR': 0.40, 'MFAP4': 0.35, 'MFAP5': 0.35, 'NOTCH3': 0.35,
        'POSTN': 0.35, 'SFRP2': 0.35, 'CXCL12': 0.25,
    })

    # Enzyme mRNAs are exceptionally abundant and also appear as background.
    # Their broad panel should have a comparable scale to structural panels.
    W0[ci['acinar']] *= 0.60
    # Secreted enzyme transcripts are prone to ambient carryover. Require
    # expression above log1p-normalized background for each enzyme separately.
    enzyme_genes = (
        'PRSS1', 'PRSS2', 'CPA1', 'CPA2', 'CPB1', 'CTRB1', 'CTRB2',
        'CTRC', 'CELA2A', 'CELA2B', 'CELA3A', 'CELA3B', 'AMY2A',
        'AMY2B', 'PNLIP', 'PNLIPRP1', 'CLPS', 'CEL', 'PLA2G1B',
    )
    for gene in enzyme_genes:
        if gene in gi:
            coefficient = float(W0[ci['acinar'], gi[gene]]) / 0.60
            W0[ci['acinar'], gi[gene]] = 0.0
            hinge('acinar', gene, 2.0, 0.80 * coefficient)
    # REG genes also occur in injury-associated ductal states.
    for gene in ('REG1A', 'REG1B'):
        if gene in gi:
            W0[ci['acinar'], gi[gene]] = 0.0
    add('acinar', {'RBPJL': 0.40, 'BHLHA15': 0.40, 'PTF1A': 0.40,
                   'SYCN': 0.30, 'GP2': 0.30})
    add('acinar', {'SYCN': 0.60, 'RBPJL': 0.50, 'BHLHA15': 0.30,
                   'PTF1A': 0.30})
    # Structural lineage transcripts are less abundant than hormone/enzyme
    # transcripts; give their multi-gene evidence correspondingly more weight.
    for name in ('ductal', 'endothelial', 'stellate'):
        W0[ci[name]] *= 1.50
    # Prefer vascular-specific molecules to shared mesenchymal transcripts.
    for gene in (
        'VWF', 'PECAM1', 'CDH5', 'CLDN5', 'ESAM', 'CLEC14A', 'PTPRB',
        'TIE1', 'TEK', 'ROBO4', 'EMCN', 'PLVAP', 'KDR', 'FLT1',
        'ADGRL4', 'EGFL7',
    ):
        if gene in gi:
            W0[ci['endothelial'], gi[gene]] *= 1.35

    # Matrix transcripts can be numerous in vascular cells as well. Saturate
    # the broad stromal panel so a coherent competing lineage can still win.
    row = W0[ci['stellate']].copy()
    out = np.zeros(len(classes), dtype=np.float32)
    out[ci['stellate']] = -1.0
    hidden_rows.append(row)
    hidden_bias.append(-25.0)
    hidden_outputs.append(out)

    # Penalize hormone-only evidence without a dense-core secretory program.
    # This is a soft gate, so a missing individual granule marker is tolerated.
    row = np.zeros(len(features), dtype=np.float32)
    for gene, weight in {
        'CHGA': 1.0, 'CHGB': 1.0, 'SCG5': 0.5, 'SCG3': 0.5,
        'CPE': 0.5, 'PCSK2': 0.5,
    }.items():
        if gene in gi:
            row[gi[gene]] = -weight
    out = np.zeros(len(classes), dtype=np.float32)
    for name in ('alpha', 'beta', 'delta', 'gamma'):
        out[ci[name]] = -1.5
    hidden_rows.append(row)
    hidden_bias.append(8.0)
    hidden_outputs.append(out)

    return {
        'W0': W0, 'b': b,
        'W1': np.stack(hidden_rows),
        'b1': np.asarray(hidden_bias, dtype=np.float32),
        'W2': np.stack(hidden_outputs, axis=1),
    }
