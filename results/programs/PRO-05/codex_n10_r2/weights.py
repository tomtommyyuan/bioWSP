"""Fixed, biologically specified sequence-sorting model; no fitting or data I/O."""
import numpy as np

AA = 'ACDEFGHIKLMNPQRSTVWY'


def build(features, classes):
    filters, columns = [], []

    def vector(values, default=0.0):
        out = np.full(20, default, dtype=float)
        for letters, value in values.items():
            for letter in letters:
                out[AA.index(letter)] = value
        return out

    def add(weight, bias, coefficients, start=0, end=None, pool='max', scale=1):
        weight = np.asarray(weight, dtype=float)
        if weight.ndim == 1:
            weight = weight[None, :]
        width = weight.shape[0]
        filters.append(dict(weight=weight / scale, bias=bias / scale,
                            start=start, end=1001-width if end is None else end,
                            pool=pool))
        columns.append(coefficients)

    def stretch(width, values, bias, coefficients, start=0, end=None,
                pool='max', scale=1, default=0):
        add(np.tile(vector(values, default), (width, 1)), bias, coefficients,
            start, end, pool, scale)

    # Coefficients: Cytoplasm, Nucleus, Membrane, ER, Mito, Golgi.
    # Smooth hydropathy scale, with strong helix-break penalties.
    hydro = dict(A=.45, C=.65, D=-.9, E=-.9, F=.8, G=0, H=-.4,
                 I=1, K=-1, L=1, M=.8, N=-.65, P=-1, Q=-.65,
                 R=-1, S=-.25, T=-.05, V=.9, W=.65, Y=.2)
    stretch(19, hydro, -7.5, [-1.9, -2.5, 2.2, 1, -.2, .8], scale=5)
    stretch(23, hydro, -10, [-.8, -1, 1.3, .1, -.1, -.2], scale=6)
    stretch(19, hydro, -11.5, [-.6, -.7, .8, .2, -.1, .15], scale=4)
    # Hydrophobic burden provides evidence for multipass proteins.
    stretch(19, hydro, -7.5, [-.8, -1, 1.5, .1, -.05, -.15],
            start=0, end=482, pool='mean', scale=.3)
    stretch(19, hydro, -7.5, [-.4, -.5, .75, .05, -.025, -.075],
            start=500, end=982, pool='mean', scale=.3)
    # Signal peptides and amino-terminal signal anchors.
    stretch(15, hydro, -5.5, [-.7, -.9, -.3, 1.3, -1.6, .3],
            start=0, end=31, scale=4)
    stretch(19, hydro, -7.5, [.1, .15, -.65, .6, -.15, 1.5],
            start=12, end=91, scale=5)
    stretch(19, hydro, -7.5, [-.4, -.5, .8, .1, -.05, -.1],
            start=70, end=482, scale=5)
    # Short membrane spans favor Golgi retention, long ones plasma membrane.
    stretch(15, hydro, -7, [-.2, -.25, .05, .35, -.1, .8],
            start=8, end=101, scale=4)
    stretch(25, hydro, -12, [-.2, -.3, .8, 0, -.1, -.4],
            start=8, end=101, scale=5)
    stretch(19, hydro, -7.5, [-.3, -.5, .4, 1, .15, .25],
            start=951, end=978, scale=5)

    # Classical basic nuclear-localization signals.
    basic = {'KR': 1, 'DE': -.8, 'H': .15, 'P': .05}
    stretch(7, basic, -3.4, [-.2, 1.3, -.15, -.15, .05, -.1], scale=2)
    stretch(12, basic, -4.3, [-.1, 1.15, -.1, -.15, .05, -.05], scale=3)
    stretch(25, basic, -6.5, [-.3, 1.15, -.15, -.2, -.05, -.1], scale=5)
    nls = np.tile(vector({'KR': 1, 'DE': -.8}, default=-.2), (5, 1))
    nls[2] = vector({'P': .2, 'DE': -.2})
    add(nls, -3, [-.2, .65, -.05, -.05, 0, 0], scale=1)
    bipartite = np.zeros((18, 20))
    bipartite[:2] = vector({'KR': 1, 'DE': -.5}, default=-.3)
    bipartite[13:18] = vector({'KR': 1, 'DE': -.5}, default=-.2)
    add(bipartite, -4.3, [-.15, .9, -.1, -.1, 0, 0], scale=2)
    # RGG RNA-binding regions and RS-domain splicing factors.
    stretch(24, {'R': 1, 'G': .35, 'K': .25, 'DE': -.5,
                 'ILVFW': -.25}, -6, [-.25, .9, -.2, -.2, -.2, -.1], scale=5)
    stretch(24, {'R': .8, 'S': .7, 'K': .35, 'DE': -.3,
                 'ILVFW': -.25}, -7, [-.2, .9, -.2, -.2, -.25, -.1], scale=5)
    # Composition is pooled over one window so short records are not doubled.
    stretch(1, {'KR': 1, 'DE': .2}, 0,
            [-.2, 2.2, -.6, -.5, -.4, -.25], end=500, pool='mean', scale=.15)
    stretch(1, {'P': 1, 'Q': .5, 'S': .35, 'G': .2}, 0,
            [.25, 1.2, -.15, -.2, -.8, .05], end=500, pool='mean', scale=.2)
    stretch(28, {'P': 1, 'Q': .65, 'S': .5, 'G': .2, 'DE': .3,
                 'ILVFWC': -.45}, -6,
            [-.15, .65, -.05, -.05, -.4, .1], scale=6)
    stretch(24, {'DE': 1, 'KR': .05, 'ILVFWC': -.2}, -7,
            [-.1, .65, -.2, .6, -.3, .15], scale=5)

    # Mitochondrial presequences: arginine-rich, helix-compatible, acid-poor.
    mito = {'R': 1.5, 'K': .1, 'A': .25, 'L': .25, 'F': .3,
            'I': .2, 'V': .1, 'M': .15, 'S': .2, 'T': .2, 'H': .1,
            'G': 0, 'P': -.25, 'DE': -1.8, 'C': -.3}
    stretch(24, mito, -4, [-.35, -.25, -.45, -.5, 2.2, -.4],
            start=0, end=17, scale=5)
    stretch(16, mito, -3.5, [-.15, -.1, -.2, -.3, .75, -.2],
            start=0, end=17, scale=4)
    # Opposite hydrophobic/basic faces of a helix with a 3.6-residue turn.
    amph = np.zeros((24, 20))
    for j in range(24):
        face = np.cos(2*np.pi*j/3.6)
        amph[j] = vector({'DE': -1.4, 'P': -.8, 'G': -.15,
                          'R': .45-.5*face, 'K': .25-.35*face,
                          'LIFMV': .15+.45*face, 'A': .15+.2*face,
                          'ST': .15-.1*face, 'C': -.2})
    add(amph, -4, [-.1, -.1, -.2, -.25, .9, -.2],
        start=0, end=35, scale=4)
    stretch(1, {'DE': 1, 'P': .5}, 0, [.05, .05, .05, .05, -1, .05],
            start=0, end=20, pool='mean', scale=.2)
    # Weak internal support when a provided record omits its targeting end.
    stretch(1, {'A': 1, 'R': .4, 'L': .25}, 0,
            [.4, -.25, 0, .05, .65, .05], end=500, pool='mean', scale=.2)
    stretch(1, {'C': 1, 'W': .3}, 0,
            [-.2, -.1, .25, -.7, -.7, -.25], end=500, pool='mean', scale=.05)
    # Mitochondrial carrier PX[DE]XX[KR] signature in a hydrophobic context.
    carrier = np.tile(vector(hydro)*.12, (16, 1))
    carrier[8] = vector({'P': 1.6}, default=-1.6)
    carrier[10] = vector({'DE': 1.6}, default=-1.6)
    carrier[13] = vector({'KR': 1.6}, default=-1.6)
    add(carrier, -4.5, [0, -.1, -.45, -.1, 1.5, -.2], scale=1.5)

    # Exact end motifs provide finite evidence, never mandatory conditions.
    def motif(pattern, coefficients, start, end=None, scale=1):
        mat = np.zeros((len(pattern), 20))
        specified = 0
        for i, letters in enumerate(pattern):
            if letters:
                mat[i] = vector({letters: 1}, default=-1)
                specified += 1
        add(mat, -(specified-.5), coefficients, start=start,
            end=start+1 if end is None else end, scale=scale)

    motif(['KHR', 'D', 'E', 'L'], [0, -.2, -.4, 7, -.3, -.3], 996)
    motif(['K', 'K', '', ''], [0, -.1, -.2, 1, -.1, .1], 996)
    motif(['K', '', 'K', '', ''], [0, -.1, -.2, .75, -.1, .1], 995)
    stretch(6, {'C': 1}, -1.5, [.3, -.4, .7, -.1, -.2, 2.5],
            start=994, end=995)
    motif(['C', 'AILVMF', 'AILVMF', 'ACLMQSF'],
          [.5, -.3, 2, -.1, -.2, .5], 996)
    # Peroxisomal targeting is negative evidence for these six labels.
    motif(['SAC', 'KRH', 'LM'], [-1, -.7, -.7, -.7, -.7, -.7], 997)
    motif(['M', 'G'], [.15, -.1, .55, 0, 0, .15], 0)
    # Coiled-coil scaffolds include golgins and nuclear scaffolds.
    stretch(28, {'EKQR': .7, 'L': .8, 'A': .25, 'P': -1,
                 'G': -.6, 'CFWY': -.4}, -9,
            [.3, .25, -.15, .15, -.3, .3], scale=6)
    # Disulfide-rich domains are more characteristic of extracellular cargos
    # than of ER-resident chaperones and Golgi-trafficking machinery.
    stretch(32, {'C': 1, 'DEKR': -.05}, -3,
            [-.25, -.2, .35, -.5, -.35, -.15], scale=3)
    # Proline-rich juxtamembrane hinges occur in type-II Golgi enzymes.
    hinge = np.zeros((32, 20))
    hinge[:19] = vector(hydro)
    hinge[22:] = vector({'P': .6, 'S': .2, 'G': .15})
    add(hinge, -9, [-.1, -.1, 0, .15, -.1, .6],
        start=5, end=91, scale=5)
    stretch(1, {'DE': 1, 'K': .4}, 0,
            [1, .25, -.25, -.15, .1, .15], end=500, pool='mean', scale=.2)

    # ER oxidoreductases and cytochrome P450 heme-binding domains.
    motif(['C', 'G', 'H', 'C'], [0, -.2, -.1, 3, 0, -.1],
          0, end=997)
    motif(['FW', '', '', 'G', '', 'RK', '', 'C', '', 'G'],
          [.1, -.2, -.1, 3, .3, -.1], 0, end=991)
    motif(['K', 'E', 'E', 'L'], [0, -.1, -.2, 5, -.1, -.1], 996)
    # Dilysine retrieval gets its strongest weight with a nearby membrane helix.
    retrieval = np.zeros((32, 20))
    retrieval[:23] = vector(hydro)*.2
    retrieval[28:30] = vector({'K': 2}, default=-2)
    add(retrieval, -5, [0, -.15, -.15, 2, 0, .15],
        start=968, end=969)
    # Early arginine is more characteristic of presequences than lysine is.
    stretch(18, {'R': 1, 'K': .1, 'DE': -1.5, 'P': -.15,
                 'A': .15, 'S': .1, 'T': .1}, -1,
            [-.05, 0, -.1, -.1, 1.2, -.1], start=0, end=7, scale=3)
    # Positively charged flanks before a signal anchor support type-II topology.
    type2 = np.zeros((32, 20))
    type2[:9] = vector({'KR': .7, 'DE': -.7})
    type2[11:30] = vector(hydro)
    add(type2, -9, [-.1, -.15, .1, .25, -.1, 1],
        start=0, end=71, scale=5)

    # Classical C2H2 zinc fingers: cysteine and histidine spacings, with
    # alternatives representing known finger geometry rather than sequences.
    for cysteine_gap in (2, 4):
        for histidine_gap in (3, 4):
            second_c = cysteine_gap + 1
            first_h = second_c + 13
            second_h = first_h + histidine_gap + 1
            pattern = [''] * (second_h + 1)
            pattern[0] = pattern[second_c] = 'C'
            pattern[first_h] = pattern[second_h] = 'H'
            motif(pattern, [-.3, 2, -.2, -.2, -.2, -.1],
                  0, end=1000-second_h)
    # N-linked glycosylation sequons provide weak luminal-domain evidence.
    glyco = np.zeros((3, 20))
    glyco[0] = vector({'N': 1}, default=-1)
    glyco[1] = vector({'P': -1})
    glyco[2] = vector({'ST': 1}, default=-1)
    add(glyco, -1.5, [-.1, -.1, .15, -.35, -.1, .1],
        start=0, end=498, pool='mean', scale=.004)
    # A cleavable signal has a hydrophobic core followed by small residues
    # at the -3 and -1 positions. Golgi type-II anchors usually persist.
    cleavage = np.zeros((24, 20))
    cleavage[:13] = vector(hydro)*.35
    cleavage[19] = vector({'AGSCT': 1}, default=-1)
    cleavage[21] = vector({'AGS': 1}, default=-1)
    cleavage[22:] = vector({'DEQ': .15, 'ILVFW': -.2})
    add(cleavage, -3.7, [-.1, -.1, -.3, .25, -.2, -.65],
        start=2, end=20, scale=1.5)

    # Signed first-residue propensity, represented exactly as relu(s)-relu(-s).
    # The first 20 residues are less likely to include mature acidic sequence
    # than a 35-residue count, and arginine is distinguished from lysine.
    early = np.tile(vector({'R': 1.5, 'K': .15, 'A': .4, 'L': .35,
                            'S': .25, 'T': .15, 'I': .15, 'F': .15,
                            'M': .1, 'V': .1, 'DE': -1.5, 'P': -.25,
                            'G': -.1, 'C': -.4, 'NQ': -.1}), (20, 1))
    early[:8] *= 1.3
    add(early, 0, [0, 0, 0, 0, .4, 0], start=0, end=1, scale=4)
    add(-early, 0, [0, 0, 0, 0, -.4, 0], start=0, end=1, scale=4)

    # Center global composition on rough ordinary human-protein composition.
    # This removes the background score that otherwise grows with the number
    # of observed residues, an especially poor assumption for partial records.
    background = vector(dict(A=.07, C=.023, D=.05, E=.07, F=.037,
                             G=.066, H=.026, I=.044, K=.057, L=.097,
                             M=.024, N=.036, P=.063, Q=.047, R=.056,
                             S=.08, T=.054, V=.06, W=.011, Y=.029))
    background /= background.sum()
    correction = np.zeros(6)
    for index in (18, 19, 26, 27, 39):
        correction -= np.asarray(columns[index]) * (
            filters[index]['weight'][0] @ background)
    stretch(1, {'ACDEFGHIKLMNPQRSTVWY': 1}, 0,
            correction.tolist(), end=500, pool='mean')

    # Rab switch-II and Arf nucleotide-binding motifs provide internal
    # evidence for vesicle-trafficking machinery even when lipidated tails
    # are missing from a partial record.
    motif(['W', 'D', 'T', 'A', 'G', 'Q'], [.6, -.2, .5, .1, -.2, 3],
          0, end=995)
    motif(['G', 'L', 'D', 'A', 'A', 'G', 'K', 'T'],
          [.5, -.2, .5, .6, -.2, 3], 0, end=993)
    # Compact Golgi membrane anchors with polar flanks on both sides.
    short_anchor = np.zeros((30, 20))
    short_anchor[:5] = vector({'KR': .5, 'DE': .15, 'ILVFW': -.3})
    short_anchor[6:23] = vector(hydro)
    short_anchor[24:] = vector({'KRDE': .4, 'QN': .2, 'ILVFW': -.3})
    add(short_anchor, -7.5, [-.1, -.1, .1, .2, -.1, .8],
        start=0, end=81, scale=4)
    motif(['C', 'C'], [.1, -.1, .2, 0, -.1, 1.5], 998)
    motif(['C', '', 'C'], [.1, -.1, .2, 0, -.1, 1.5], 997)
    # Repeated carrier signatures support the three homologous modules of
    # SLC25 mitochondrial carriers; count only one input window.
    add(carrier, -4.5, [0, -.05, -.1, -.05, 1, -.05],
        start=0, end=485, pool='mean', scale=.004)
    # Cytosolic Hsp70/Hsp90 tails and nuclear PCNA-interacting PIP boxes.
    motif(['E', 'E', 'V', 'D'], [2, .2, -.1, -.2, -.2, -.1], 996)
    motif(['Q', '', '', 'ILM', '', '', 'FY', 'FY'],
          [-.15, .7, -.1, -.1, -.1, -.05], 0, end=993)
    # Modest evidence for a folded soluble domain. The much stronger membrane
    # penalties still apply if hydrophobicity reaches a transmembrane level.
    stretch(32, hydro, -1, [.5, 0, 0, 0, 0, 0], scale=6)

    names = ['Cytoplasm', 'Nucleus', 'Cell membrane',
             'Endoplasmic reticulum', 'Mitochondrion', 'Golgi apparatus']
    order = [names.index(name) for name in classes]
    return {'filters': filters,
            'V': np.asarray(columns, dtype=float).T[order],
            'b': np.asarray([-.3, -1.8, -1.5, -1.8, -.9, -2.1])[order]}
