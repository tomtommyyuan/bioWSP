import numpy as np


def build(features, classes):
    """Hand-written pancreatic lineage scores; no data access or fitting."""
    genes = {gene: i for i, gene in enumerate(features)}
    labels = {label: i for i, label in enumerate(classes)}
    W0 = np.zeros((len(classes), len(features)), dtype=np.float64)
    b = np.zeros(len(classes), dtype=np.float64)
    hidden_rows, hidden_biases, hidden_outputs = [], [], []
    endocrine_program = {
        'CHGA': 0.70, 'CHGB': 0.70, 'SCG5': 0.40, 'CPE': 0.40,
        'SCG2': 0.30, 'SCG3': 0.30, 'PCSK2': 0.30,
        'NEUROD1': 0.50, 'ISL1': 0.50, 'PAX6': 0.30,
    }

    def add(label, markers):
        for gene, weight in markers.items():
            if gene in genes:
                W0[labels[label], genes[gene]] += weight

    def hinge(label, gene, threshold, weight):
        if gene not in genes:
            return
        row = np.zeros(len(features), dtype=np.float64)
        row[genes[gene]] = 1.0
        output = np.zeros(len(classes), dtype=np.float64)
        output[labels[label]] = weight
        hidden_rows.append(row)
        hidden_biases.append(-threshold)
        hidden_outputs.append(output)

    # Islet hormones must exceed a low-expression ambient-RNA allowance.
    for label, gene, weight in [
        ('alpha', 'GCG', 2.4), ('beta', 'INS', 2.4),
        ('delta', 'SST', 3.2), ('gamma', 'PPY', 3.3),
    ]:
        hinge(label, gene, 2.0, weight)
        add(label, {'CHGA': 0.30, 'CHGB': 0.30, 'SCG5': 0.15,
                    'CPE': 0.15, 'NEUROD1': 0.15, 'ISL1': 0.10})
        if gene not in genes:
            continue
        # A hormone alone is insufficient: bound its contribution by an
        # independent endocrine secretory program plus a small allowance.
        row = np.zeros(len(features), dtype=np.float64)
        row[genes[gene]] = weight
        for support, coefficient in endocrine_program.items():
            if support in genes:
                row[genes[support]] -= coefficient
        output = np.zeros(len(classes), dtype=np.float64)
        output[labels[label]] = -1.0
        hidden_rows.append(row)
        hidden_biases.append(-2.0 * weight - 3.0)
        hidden_outputs.append(output)

    add('alpha', {'ARX': 0.70, 'MAFB': 0.75, 'IRX2': 0.65,
                  'IRX1': 0.35, 'GC': 0.65, 'TTR': 0.30,
                  'DPP4': 0.30, 'LOXL4': 0.30, 'PCSK2': 0.25})
    hinge('beta', 'IAPP', 1.5, 1.20)
    add('beta', {'G6PC2': 0.85, 'PCSK1': 0.70,
                 'PDX1': 0.45, 'MAFA': 0.40, 'NKX6-1': 0.45,
                 'SLC30A8': 0.35, 'ERO1B': 0.30, 'NPTX2': 0.25,
                 'ADCYAP1': 0.30})
    add('delta', {'HHEX': 1.20, 'RBP4': 0.30, 'GHSR': 0.70,
                  'LEPR': 0.35, 'BCHE': 0.40})
    add('gamma', {'PYY': 1.50, 'ETV1': 0.45, 'SLC6A4': 0.40,
                  'TPH1': 0.30, 'FEV': 0.25})

    # Independent digestive enzymes give an acinar identity despite
    # occasional ambient hormone molecules in exocrine cells.
    add('acinar', {'PRSS1': 0.65, 'PRSS2': 0.65, 'CPA1': 0.85,
                   'CPA2': 0.50, 'CPB1': 0.65, 'CTRB1': 0.50,
                   'CTRB2': 0.50, 'CTRC': 0.40, 'CELA2A': 0.45,
                   'CELA3A': 0.45, 'CELA3B': 0.45, 'PNLIP': 0.65,
                   'CLPS': 0.45, 'CEL': 0.45, 'PLA2G1B': 0.40,
                   'AMY2A': 0.45, 'AMY2B': 0.30, 'GP2': 0.80,
                   'RBPJL': 1.00, 'BHLHA15': 0.80, 'PTF1A': 0.80,
                   'SYCN': 0.80, 'CUZD1': 1.00,
                   'AQP8': 1.00, 'PDIA2': 1.00, 'ERP27': 0.70,
                   'REG1A': 0.10, 'REG1B': 0.10})
    add('ductal', {'KRT19': 2.00, 'KRT7': 1.50, 'CFTR': 1.50,
                   'SPP1': 0.70, 'ANXA4': 0.90, 'MUC1': 0.45,
                   'SOX9': 0.80, 'HNF1B': 0.75, 'CLDN4': 1.00,
                   'CLDN7': 0.35, 'SLC4A4': 0.80, 'KRT17': 0.40,
                   'KRT23': 0.35, 'TACSTD2': 0.55, 'WFDC2': 0.45,
                   'TFF1': 0.20, 'TFF2': 0.20, 'MUC5B': 0.30,
                   'KRT8': 0.10, 'KRT18': 0.10, 'MMP7': 0.85,
                   'DEFB1': 0.75, 'TSPAN8': 0.50, 'FXYD3': 0.40,
                   'ELF3': 0.50, 'KLF5': 0.40, 'BICC1': 0.50,
                   'VTCN1': 0.50, 'SLC26A6': 0.40, 'LGALS3': 0.25})
    add('ductal', {'MUC13': 0.50, 'PROM1': 0.45, 'KRT80': 0.40})
    add('ductal', {'SCTR': 1.00, 'DCDC2': 0.70, 'PKHD1': 0.50,
                   'CA2': 0.40, 'CA12': 0.60, 'CLDN10': 0.50})
    # Lineage transcription factors and duct-specific transport distinguish
    # epithelial identities even when digestive enzymes cross-contaminate.
    add('acinar', {'CFTR': -0.50, 'SOX9': -0.40, 'HNF1B': -0.40,
                   'KRT19': -0.30, 'KRT7': -0.20})
    add('ductal', {'RBPJL': -0.50, 'BHLHA15': -0.50, 'PTF1A': -0.50})
    add('endothelial', {'VWF': 1.75, 'PECAM1': 1.75, 'CDH5': 1.50,
                        'KDR': 1.00, 'FLT1': 0.85, 'ESAM': 0.85,
                        'EMCN': 0.65, 'EGFL7': 0.65, 'PLVAP': 0.65,
                        'RAMP2': 0.75, 'CLDN5': 1.25, 'ROBO4': 0.85,
                        'CLEC14A': 0.55, 'ECSCR': 0.55, 'ERG': 0.40,
                        'ENG': 0.35, 'GNG11': 0.30, 'EPAS1': 0.25,
                        'RBP7': 0.80, 'RGCC': 0.70, 'TIE1': 0.70,
                        'TEK': 0.65, 'CD93': 0.60, 'SOX18': 0.55,
                        'SOX17': 0.55, 'CALCRL': 0.55, 'AQP1': 0.40,
                        'ADGRL4': 0.55, 'ELTD1': 0.55, 'EHD3': 0.40,
                        'GPIHBP1': 0.70, 'TMEM100': 0.70, 'BTNL9': 0.55,
                        'CA4': 0.65, 'ADGRF5': 0.50, 'ESM1': 0.50})
    add('stellate', {'COL1A1': 0.85, 'COL1A2': 0.85, 'COL3A1': 0.85,
                     'DCN': 1.00, 'LUM': 0.85, 'COL6A1': 0.50,
                     'COL6A2': 0.50, 'COL6A3': 0.50, 'PDGFRA': 0.55,
                     'PDGFRB': 0.55, 'RGS5': 0.50, 'ACTA2': 0.35,
                     'TAGLN': 0.35, 'CYGB': 1.00, 'RBP1': 0.80,
                     'SPARC': 0.25, 'FBLN1': 0.40, 'C1R': 0.30,
                     'C1S': 0.30, 'CFD': 0.30, 'APOD': 0.25,
                     'COL14A1': 0.40, 'DPT': 0.40, 'CXCL12': 0.35,
                     'ADIRF': 0.70, 'ADH1B': 0.65, 'PTGDS': 0.40,
                     'C7': 0.35, 'FBLN2': 0.40, 'FBN1': 0.40,
                     'MFAP4': 0.50, 'COL15A1': 0.50, 'MMP2': 0.40,
                     'CCDC80': 0.40, 'SFRP2': 0.50, 'LRAT': 1.00})

    # Digestive enzymes are abundant in the soup from dissociated acini.
    # Only expression beyond a small per-gene background counts as acinar.
    for gene in ('PRSS1 PRSS2 CPA1 CPA2 CPB1 CTRB1 CTRB2 CTRC CELA2A '
                 'CELA3A CELA3B PNLIP CLPS CEL PLA2G1B AMY2A AMY2B '
                 'REG1A REG1B').split():
        if gene in genes:
            weight = W0[labels['acinar'], genes[gene]]
            W0[labels['acinar'], genes[gene]] = 0.0
            threshold = 3.0 if gene in ('PRSS1', 'PRSS2', 'REG1A', 'REG1B') else 2.0
            hinge('acinar', gene, threshold, weight)

    # Lack of a coordinated endocrine program is evidence against all
    # four islet subtypes, even when several ambient hormones are present.
    row = np.zeros(len(features), dtype=np.float64)
    for gene, weight in endocrine_program.items():
        if gene in genes:
            row[genes[gene]] = -weight
    output = np.zeros(len(classes), dtype=np.float64)
    for label in ('alpha', 'beta', 'delta', 'gamma'):
        output[labels[label]] = -1.0
    hidden_rows.append(row)
    hidden_biases.append(4.0)
    hidden_outputs.append(output)

    return {'W0': W0, 'b': b, 'W1': np.stack(hidden_rows),
            'b1': np.asarray(hidden_biases), 'W2': np.stack(hidden_outputs, axis=1)}
