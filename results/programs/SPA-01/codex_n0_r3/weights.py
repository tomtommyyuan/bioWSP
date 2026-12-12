import numpy as np


def build(features, classes):
    """Construct a fixed, knowledge-based classifier; no fitting or external I/O.

    Each program is a hand-weighted sum of log-normalized expression. Its
    contribution is capped using s - relu(s - cap). Additional bounded hinges
    express relative enrichment. Both operations use the one permitted hidden
    layer directly; the enrichment hinges use raw, not capped, program sums.
    """
    order = ('L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'WM')
    if len(classes) != 7 or set(classes) != set(order):
        raise ValueError('Expected the six cortical layers and WM.')
    idx = {gene: i for i, gene in enumerate(features)}
    output_order = [order.index(label) for label in classes]
    n = len(features)
    W0 = np.zeros((7, n), dtype=np.float32)
    # A weak L3 fallback, rather than a majority-class frequency prior.
    b = np.array([-0.15, -0.40, 0.10, -0.40, -0.30, -0.35, -0.65],
                 dtype=np.float32)[output_order]
    hidden_rows, hidden_biases, hidden_outputs = [], [], []
    raw_programs = {}

    def class_vector(values):
        return np.asarray(values, dtype=np.float32)[output_order]

    def add_hidden(vector, bias, outputs):
        hidden_rows.append(vector.copy())
        hidden_biases.append(bias)
        hidden_outputs.append(outputs.copy())

    def program(name, genes, cap, gains):
        vector = np.zeros(n, dtype=np.float32)
        for gene, coefficient in genes.items():
            if gene in idx:
                vector[idx[gene]] += coefficient
        raw_programs[name] = vector
        gains = class_vector(gains)
        W0[:] += gains[:, None] * vector[None, :]
        add_hidden(vector, -cap, -gains)

    # Gains below are always in L1, L2, L3, L4, L5, L6, WM order.
    # Broad neuronal expression supplies a reference for cell composition.
    program('neuronal', {
        'SNAP25': .24, 'SYT1': .19, 'SYP': .12, 'RBFOX3': .10,
        'STMN2': .12, 'TUBB3': .08, 'ELAVL3': .08,
    }, 4.0, [-.55, .00, .12, .05, .08, .02, -.90])
    program('excitatory', {
        'SLC17A7': .40, 'CAMK2A': .25, 'NRGN': .16, 'SATB2': .12,
    }, 3.8, [-.32, .02, .15, .10, .12, .05, -.55])

    # L1: astrocytic/neuropil-rich tissue, RELN/NDNF cells, and occasional pia.
    # Astrocytes alone are insufficient evidence: they also occur in WM.
    program('astrocytic', {
        'AQP4': .32, 'GFAP': .24, 'SLC1A3': .20, 'GJA1': .16,
        'ALDH1L1': .13, 'GLUL': .08, 'SPARCL1': .08, 'CLU': .09,
    }, 4.0, [.90, -.08, -.08, -.08, -.08, -.03, .05])
    program('marginal', {
        'RELN': .62, 'NDNF': .40, 'LAMP5': .16, 'CXCL14': .14,
    }, 3.2, [.95, .15, -.05, -.12, -.10, -.05, -.10])
    program('pial', {
        'COL1A1': .22, 'COL1A2': .22, 'COL3A1': .18,
        'DCN': .25, 'LUM': .20,
    }, 2.2, [.80, -.08, -.08, -.08, -.08, -.08, .00])

    # Shared upper-layer identity, followed by shallow and deeper L2/3 cues.
    # CALB2/LAMP5/RELN are not exclusive to L2; their contributions are bounded.
    program('upper', {
        'CUX2': .60, 'CUX1': .20, 'LINC00507': .55,
    }, 3.3, [-.18, .82, .75, .10, -.22, -.30, -.25])
    program('shallow', {
        'HPCA': .28, 'HPCAL1': .32, 'RASGRF2': .24,
    }, 2.6, [-.08, 1.10, .20, .05, -.10, -.15, -.15])
    program('superficial_cells', {
        'CALB2': .40, 'LAMP5': .32, 'RELN': .12,
    }, 2.5, [.15, .95, .12, -.12, -.12, -.16, -.12])
    program('layer3_it', {
        'FREM3': .70, 'CBLN2': .22, 'CARTPT': .18,
    }, 3.0, [-.10, .15, 1.05, .20, .04, -.10, -.10])
    program('neurofilament', {
        'NEFM': .18, 'NEFH': .14, 'NEFL': .08,
    }, 1.8, [-.10, -.50, .65, .15, .30, .08, -.15])

    # RORB is a strong middle-layer cue, with weaker evidence from its program.
    # PDGFD is deliberately weak because vascular cells can also express it.
    program('granular', {
        'RORB': .88, 'SCNN1A': .30, 'KCNH8': .22,
        'KCNIP2': .15, 'PDGFD': .12,
    }, 4.0, [-.15, -.30, .15, 1.25, -.12, -.22, -.18])

    # PCP4 also helped define the supplied histological labels. It is strong
    # evidence for L5 but can occur in L6 and is not treated as exclusive.
    program('pcp4', {'PCP4': .80},
            4.0, [-.10, -.20, -.15, -.16, 1.10, .18, -.15])
    program('deep_projection', {
        'FEZF2': .50, 'BCL11B': .40, 'ETV1': .28,
        'POU3F1': .22, 'CRYM': .16,
    }, 3.2, [-.12, -.25, -.18, -.15, .80, .22, -.10])

    # Human deep-layer IT and corticothalamic signatures complement each other.
    program('deep_it', {
        'THEMIS': .60, 'SULF2': .22, 'TSHZ2': .16,
    }, 2.5, [-.10, -.25, -.20, -.20, .15, 1.00, -.05])
    program('corticothalamic', {
        'TLE4': .58, 'FOXP2': .48, 'SYT6': .52, 'TBR1': .18,
    }, 3.3, [-.10, -.28, -.20, -.30, -.20, 1.15, -.10])
    program('subplate', {
        'CTGF': .42, 'CPLX3': .22, 'NR4A2': .22, 'KCNK2': .16,
    }, 2.2, [.05, -.10, -.10, -.10, .08, .65, .03])

    # Several oligodendrocyte genes prevent MBP alone from dictating the label.
    # Modest myelin supports L6; strong myelin with few neurons supports WM.
    program('myelin', {
        'MBP': .26, 'PLP1': .28, 'MOBP': .48,
        'CNP': .20, 'MAG': .24, 'MOG': .28,
    }, 6.5, [-.32, -.10, -.08, -.08, -.06, .14, .95])
    program('mature_oligodendrocyte', {
        'CLDN11': .24, 'MAL': .16, 'OPALIN': .26, 'ERMN': .28,
        'UGT8': .16, 'ASPA': .16, 'GPR37': .12, 'SOX10': .12,
    }, 3.2, [-.15, -.06, -.06, -.06, -.04, .08, .70])

    def enrichment(terms, threshold, cap, gains):
        # clip(sum(a_i * raw_program_i) - threshold, 0, cap), expressed
        # exactly as two ReLUs. No composition of hidden layers is needed.
        vector = np.zeros(n, dtype=np.float32)
        for name, coefficient in terms.items():
            vector += coefficient * raw_programs[name]
        gains = class_vector(gains)
        add_hidden(vector, -threshold, gains)
        add_hidden(vector, -threshold - cap, -gains)

    enrichment({
        'myelin': 1.0, 'mature_oligodendrocyte': .70,
        'neuronal': -1.10, 'excitatory': -.65,
    }, 1.4, 3.0, [0, 0, 0, 0, 0, 0, .45])
    enrichment({
        'astrocytic': 1.0, 'neuronal': -.50, 'excitatory': -.40,
        'myelin': -.35, 'mature_oligodendrocyte': -.20,
    }, .4, 2.5, [.45, 0, 0, 0, 0, 0, 0])
    enrichment({
        'marginal': 1.0, 'pial': .50, 'excitatory': -.40, 'myelin': -.20,
    }, .6, 2.0, [.30, 0, 0, 0, 0, 0, 0])
    enrichment({
        'shallow': 1.0, 'superficial_cells': 1.0, 'neurofilament': -.50,
        'excitatory': -.35, 'granular': -.25, 'corticothalamic': -.30,
    }, .6, 2.0, [0, .20, 0, 0, 0, 0, 0])
    enrichment({
        'granular': 1.0, 'upper': -.50, 'pcp4': -.40,
        'corticothalamic': -.35, 'deep_it': -.35,
    }, .75, 2.5, [0, 0, 0, .50, 0, 0, 0])
    enrichment({
        'pcp4': 1.0, 'deep_projection': .40, 'corticothalamic': -.55,
        'deep_it': -.40, 'granular': -.25,
    }, .6, 2.5, [0, 0, 0, 0, .25, 0, 0])
    enrichment({
        'corticothalamic': 1.0, 'deep_it': .70, 'subplate': .25,
        'upper': -.35, 'granular': -.20,
    }, .5, 2.5, [0, 0, 0, 0, 0, .22, 0])

    return {
        'W0': W0,
        'b': b,
        'W1': np.stack(hidden_rows).astype(np.float32),
        'b1': np.asarray(hidden_biases, dtype=np.float32),
        'W2': np.stack(hidden_outputs, axis=1).astype(np.float32),
    }
