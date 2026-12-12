"""A deterministic, hand-written model of human protein sorting signals."""
import numpy as np

AA = 'ACDEFGHIKLMNPQRSTVWY'


def build(features, classes):
    filters, columns = [], []

    def add(name, weight, bias, output, start=0, end=None, pool='max'):
        w = np.asarray(weight, dtype=float)
        if w.ndim == 1:
            w = w[None, :]
        if end is None:
            end = 501 - len(w)  # Never convolve across the two-window join.
        filters.append(dict(weight=w, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        columns.append(output)

    def table(groups, default=0.0):
        v = np.full(20, default, dtype=float)
        for letters, value in groups:
            for letter in letters:
                v[AA.index(letter)] = value
        return v

    def uniform(name, width, groups, bias, scale, output,
                start=0, end=None, pool='max'):
        add(name, np.tile(table(groups) * scale, (width, 1)), bias,
            output, start, end, pool)

    def motif(name, width, sites, output, start=0, end=None, slack=0.5):
        # A contact scores +1 for a match, -1 otherwise. All contacts must
        # match when slack < 2; slack controls the exact-match amplitude.
        w = np.zeros((width, 20))
        for pos, letters in sites.items():
            w[pos] = table([(letters, 1.0)], default=-1.0)
        add(name, w * 2, -2 * (len(sites) - slack), output, start, end)

    # Output order: cytoplasm, nucleus, plasma membrane, ER, mitochondria, Golgi.
    # Means use only the first window, so short proteins are not counted twice.
    uniform('coverage', 1, [(AA, 1)], 0, 1,
            [-0.15, 0.15, 0, 0, -0.15, 0], end=500, pool='mean')
    for name, letters, out in [
        ('basic_fraction', 'KR', [-0.4, 3.0, -0.8, -0.7, 0.4, 0.2]),
        ('acid_fraction', 'DE', [0.0, 0.2, -0.8, 0.6, -1.5, 0.6]),
        ('disorder_fraction', 'QSP', [-1.0, 3.0, -0.4, -0.4, -0.5, 0.2]),
        ('cysteine_fraction', 'C', [-1.0, 0.0, 2.5, -2.0, -1.0, -2.0]),
        ('arginine_fraction', 'R', [-0.2, 0.8, 0.0, -0.3, 0.8, 0.0]),
        ('hydrophobic_fraction', 'ILVFWYM', [1.5, -2.0, 0.3, 0.3, 0.4, 0.0]),
        ('aspartate_fraction', 'D', [2.5, -0.7, 0, 0, 0, 0]),
        ('glutamate_fraction', 'E', [-0.5, 0.4, 0, 0, 0, 0]),
    ]:
        uniform(name, 1, [(letters, 1)], 0, 1, out, end=500, pool='mean')

    # Alanine is helix-forming but substantially less hydrophobic than
    # Ile/Leu/Val/Phe. This avoids calling alanine-rich soluble regions TMs.
    hydro = [('ILVF', 1.0), ('MW', 0.8), ('C', 0.65), ('A', 0.45),
             ('Y', 0.4), ('T', 0.0), ('S', -0.05), ('G', 0.0),
             ('NQ', -0.7), ('P', -0.65),
             ('H', -0.6), ('DEKR', -1.3)]
    uniform('transmembrane_21', 21, hydro, -1.35, 3 / 21,
            [-1.4, -1.7, 2.0, 0.9, -0.7, 0.3])
    uniform('internal_transmembrane_23', 23, hydro, -1.35, 3 / 23,
            [-0.6, -0.7, 1.2, 0.35, -0.3, 0.1], start=60)
    uniform('long_transmembrane_29', 29, hydro, -1.30, 3 / 29,
            [-0.4, -0.4, 0.8, -0.9, -0.3, -0.4])
    uniform('transmembrane_abundance', 19, hydro, -1.35, 3 / 19,
            [-7.0, -8.0, 8.0, 3.0, -3.0, 0.5], pool='mean')
    uniform('last_window_transmembrane', 23, hydro, -1.45, 3 / 23,
            [-0.4, -0.5, 0.7, 0.3, -0.2, 0.0], start=500, end=978)
    uniform('c_terminal_membrane_anchor', 19, hydro, -1.3, 3 / 19,
            [-0.35, -0.4, 0.6, 0.85, 0.15, 0.25], start=930, end=982)
    # Tail-anchored ER proteins often have a shorter, less hydrophobic
    # span than plasma-membrane proteins. Compare two lengths locally.
    uniform('short_ER_tail_anchor', 15, hydro, -1.4, 3 / 15,
            [0, 0, 0, 0.9, 0, 0], start=950, end=986)
    uniform('long_tail_span_comparison', 25, hydro, -1.3, 3 / 25,
            [0, 0, 0, -0.75, 0, 0], start=950, end=976)
    uniform('n_terminal_signal_core', 15, hydro, -1.40, 3 / 15,
            [-0.8, -0.9, 0.3, 0.85, -1.2, 0.0], end=36)
    uniform('delayed_n_terminal_anchor', 19, hydro, -1.35, 3 / 19,
            [-0.25, -0.3, 0.25, 0.3, -0.3, 2.0], start=16, end=51)

    # Hydrophobic core followed by a small-residue signal-peptidase site.
    w = np.zeros((23, 20))
    w[:14] = table(hydro) / 7
    w[14:20] = table([('ASTGQN', 0.04), ('DEKR', -0.10), ('P', -0.12)])
    w[20] = table([('AGSTC', 0.30)], -0.15)
    w[22] = table([('AGSC', 0.30)], -0.20)
    add('signal_peptide_cleavage', w, -1.65,
        [-0.5, -0.6, 0.1, 0.65, -0.75, -1.1], end=31)

    # Shorter membrane-spanning helices suit the thinner early-secretory
    # membranes; very long hydrophobic spans more often suit the cell surface.
    uniform('short_secretory_membrane_helix', 15, hydro, -1.4, 3 / 15,
            [0, 0, 0, 0.7, 0, 0.45])
    uniform('very_early_signal_helix', 19, hydro, -1.35, 3 / 19,
            [0, 0, 0, 0, 0, -0.6], end=9)

    # A basic cytosolic N-tail immediately before a type-II signal anchor.
    w = np.zeros((30, 20))
    w[:7] = table([('KR', 0.22), ('DE', -0.18)])
    w[10:29] = table(hydro) / 8
    add('basic_type_II_anchor', w, -1.75,
        [-0.2, -0.3, 0.2, 0.3, -0.35, 2.0], end=31)

    # Mitochondrial presequences enrich arginine and helix-forming residues,
    # and strongly deplete acid and proline. Missing signals are not proof
    # of absence: the input may be an incomplete sequence record.
    targeting = [('R', 2.5), ('K', 0.2), ('A', 0.35), ('L', 0.5),
                 ('IV', 0.25), ('MF', 0.25), ('W', 0.1), ('S', 0.25),
                 ('T', 0.25), ('Q', 0.0), ('H', 0.1), ('G', -0.1),
                 ('P', -0.8), ('DE', -2.5), ('N', -0.1), ('C', -0.2)]
    uniform('mitochondrial_presequence', 24, targeting, -0.30, 1 / 8,
            [-0.15, -0.15, -0.1, -0.15, 1.2, -0.1], end=4)
    # An initial methionine supports (but cannot prove) a biological
    # N-terminus. Split the evidence between a permissive detector and a
    # detector requiring Met at position zero, retaining some sensitivity
    # when the record is partial. The +8 contact and -8 bias cancel only
    # for Met; the largest possible non-Met score is below zero.
    w = np.tile(table(targeting) / 8, (24, 1))
    w[0, AA.index('M')] += 8
    add('initiator_supported_presequence', w, -8.30,
        [-0.2, -0.2, -0.2, -0.2, 1.2, -0.2], end=1)
    uniform('short_presequence', 16, targeting, -0.30, 1 / 6,
            [-0.1, -0.1, -0.1, -0.1, 0.85, -0.1], end=1)
    w = np.zeros((18, 20))
    for j in range(18):
        phase = np.cos(2 * np.pi * j / 3.6)
        w[j] = table([('AILMVF', 1 + 0.6 * phase),
                      ('R', 1.4 * (1 - 0.6 * phase)),
                      ('K', 0.65 * (1 - 0.6 * phase)), ('STQH', 0.2),
                      ('DE', -2.5), ('P', -1.2), ('G', -0.3)]) / 6
    add('mitochondrial_amphipathic_helix', w, -1.8,
        [-0.1, -0.15, -0.1, -0.2, 0.7, -0.1], end=10)
    # The carrier-family consensus allows Leu/His as well as Arg after
    # the conserved salt-bridge residues (e.g. the PIERVKLLL pattern).
    motif('mitochondrial_carrier_signature', 9,
          {0: 'P', 2: 'DE', 4: 'LIVAT', 5: 'KR', 7: 'LRH', 8: 'LIVMFY'},
          [0, -0.2, -0.1, -0.1, 2.0, -0.1])
    motif('mitochondrial_carrier_second_signature', 9,
          {0: 'DE', 1: 'G', 6: 'FWY', 7: 'KR', 8: 'G'},
          [0, -0.1, -0.1, -0.1, 1.8, -0.1])
    w = np.zeros((32, 20))
    w[:19] = table(hydro) / 12
    w[25:] = table([('KR', 0.3), ('DE', -0.5)])
    add('basic_mitochondrial_tail_anchor', w, -1.05,
        [0, 0, 0.1, 0.25, 0.75, 0.1], start=968, end=969)
    uniform('alanine_fraction', 1, [('A', 1)], 0, 1,
            [0, 0, 0, 0, 2.0, 0], end=500, pool='mean')
    uniform('proline_fraction', 1, [('P', 1)], 0, 1,
            [0, 0, 0, 0, -3.0, 0], end=500, pool='mean')
    uniform('serine_threonine_fraction', 1, [('ST', 1)], 0, 1,
            [0, 0, 0, 0, -2.0, 0], end=500, pool='mean')

    # Nuclear import and nucleic-acid-binding domains.
    uniform('compact_basic_cluster', 8,
            [('KR', 1), ('H', 0.2), ('DE', -1)], -0.85, 1 / 4,
            [-0.30, 1.65, -0.10, -0.1, -0.75, -0.3])
    uniform('extended_basic_cluster', 16,
            [('KR', 1), ('H', 0.2), ('DE', -1), ('PG', -0.1)],
            -0.8, 1 / 6, [-0.3, 1.0, -0.1, -0.1, -0.7, -0.4])
    motif('bipartite_nuclear_import', 16,
          {0: 'KR', 1: 'KR', 12: 'KR', 13: 'KR', 14: 'KR'},
          [-0.1, 0.7, -0.1, -0.1, -0.1, 0.0], slack=1.1)
    uniform('serine_arginine_splicing_region', 12,
            [('R', 1.0), ('S', 0.65), ('K', 0.25), ('DE', -0.7)],
            -1.3, 1 / 5, [0.1, 0.8, -0.1, -0.1, -0.4, -0.1])
    uniform('RGG_RNA_binding_region', 16,
            [('R', 1.0), ('G', 0.4), ('DE', -0.8)],
            -1.3, 1 / 6, [0.35, 0.7, -0.15, -0.15, -0.6, -0.1])
    motif('homeodomain', 6,
          {0: 'W', 1: 'F', 2: 'Q', 3: 'NR', 4: 'R', 5: 'KR'},
          [-0.2, 1.6, -0.2, -0.2, -0.2, -0.2], slack=1.1)
    motif('RNP1_RNA_recognition', 8,
          {0: 'KR', 1: 'G', 2: 'FY', 3: 'GA', 4: 'FY', 5: 'VIL', 7: 'FY'},
          [0.5, 0.65, -0.15, -0.15, -0.1, -0.1], slack=1.1)
    for gap in (2, 4):
        w = np.zeros((23 + gap - 2, 20))
        for pos, letters in [(0, 'C'), (gap + 1, 'C'), (gap + 14, 'H')]:
            w[pos] = table([(letters, 2.0)])
        for pos in range(gap + 18, gap + 21):
            w[pos] = table([('H', 2.0)])
        add('C2H2_zinc_finger', w, -7,
            [-0.35, 1.3, -0.15, -0.15, -0.15, -0.15])
        add('last_window_C2H2_zinc_finger', w, -7,
            [-0.15, 0.8, 0, 0, 0, 0], start=500, end=1001-len(w))
    motif('last_window_homeodomain', 6,
          {0: 'W', 1: 'F', 2: 'Q', 3: 'NR', 4: 'R', 5: 'KR'},
          [-0.1, 0.7, -0.1, -0.1, -0.1, -0.1], start=500, end=995,
          slack=1.1)
    uniform('last_window_basic_cluster', 12,
            [('KR', 1), ('H', 0.2), ('DE', -1)], -0.9, 1 / 5,
            [-0.1, 0.65, -0.1, -0.1, -0.5, -0.3], start=500, end=989)

    # Luminal ER retrieval and cytosolic coatomer-binding tails.
    motif('ER_luminal_retrieval', 4,
          {0: 'KRHQ', 1: 'DEN', 2: 'E', 3: 'LF'},
          [-0.3, -0.4, -0.5, 3.5, -0.3, 0.25], start=996, end=997)
    motif('ER_dilysine_KKxx', 4, {0: 'K', 1: 'K'},
          [-0.1, -0.1, -0.2, 1.7, -0.1, 0.1], start=996, end=997)
    motif('ER_dilysine_KxKxx', 5, {0: 'K', 2: 'K'},
          [-0.1, -0.1, -0.2, 1.5, -0.1, 0.1], start=995, end=996)
    motif('protein_disulfide_isomerase', 4,
          {0: 'C', 1: 'G', 2: 'H', 3: 'C'},
          [-0.15, -0.2, -0.1, 1.5, -0.1, 0.0])
    motif('PDI_active_site_context', 5,
          {0: 'W', 1: 'C', 2: 'G', 3: 'HN', 4: 'C'},
          [-0.1, -0.15, -0.1, 0.8, -0.1, 0.0], slack=1.1)
    motif('cytochrome_P450_heme_binding', 10,
          {0: 'FW', 1: 'SGNH', 3: 'GD', 5: 'RKHPT', 7: 'C',
           8: 'LIVMFAP', 9: 'GAD'},
          [-0.2, -0.25, 0.0, 1.5, 0.4, -0.1], slack=1.1)

    # C-terminal prenylation: Rab proteins often visit the Golgi, whereas
    # CaaX proteins more broadly associate with the plasma membrane.
    motif('Rab_terminal_CC', 2, {0: 'C', 1: 'C'},
          [0.2, -0.15, 0.6, -0.1, -0.1, 1.1], start=998, end=999)
    motif('Rab_terminal_CxC', 3, {0: 'C', 2: 'C'},
          [0.2, -0.15, 0.6, -0.1, -0.1, 1.1], start=997, end=998)
    motif('Rab_terminal_CCxx', 4, {0: 'C', 1: 'C'},
          [0.1, -0.1, 0.35, -0.1, -0.1, 0.65], start=996, end=997)
    motif('Rab_switch_II', 7,
          {0: 'W', 1: 'D', 2: 'T', 3: 'A', 4: 'G', 5: 'Q', 6: 'E'},
          [0.2, -0.2, 0.35, 0.0, -0.1, 1.3])
    motif('ARF_family_switch', 6,
          {0: 'D', 1: 'V', 2: 'G', 3: 'G', 4: 'Q', 5: 'D'},
          [0.2, -0.2, 0.35, 0.0, -0.1, 1.3])
    motif('CAAX_prenylation', 4,
          {0: 'C', 1: 'AILMVF', 2: 'AILMVF', 3: 'ACMSQFL'},
          [0.25, -0.2, 1.25, -0.15, -0.15, 0.35], start=996, end=997)
    motif('N_myristoylation', 6, {0: 'M', 1: 'G', 5: 'STACNG'},
          [0.2, -0.1, 0.55, -0.1, -0.1, 0.25], start=0, end=1)
    motif('peroxisomal_PTS1', 3, {0: 'SAC', 1: 'KRH', 2: 'LM'},
          [-0.35, -0.45, -0.3, -0.5, -0.8, -0.35], start=997, end=998)

    # Coiled-coil tethers and low-complexity nuclear regions are weak
    # supporting evidence, not hard location assignments.
    uniform('coiled_coil_composition', 28,
            [('EKQR', 0.8), ('LA', 0.35), ('PG', -1.0), ('CWFY', -0.5)],
            -1.2, 1 / 8, [0.15, 0.15, -0.1, -0.15, -0.3, 0.7])
    uniform('acidic_patch', 20,
            [('DE', 1), ('KR', -0.8)], -0.8, 1 / 7,
            [0.1, 0.1, -0.15, 0.05, -0.35, 0.1])
    uniform('glutamine_proline_region', 24,
            [('QP', 1), ('S', 0.3), ('ILVFW', -0.2)], -0.8, 1 / 8,
            [-0.3, 0.55, -0.1, -0.1, -0.2, -0.25])

    V = np.asarray(columns, dtype=float).T
    # Center composition evidence on a rough, hand-specified amino-acid
    # background. Padding then tends toward neutral evidence, rather than
    # making a short fragment look mitochondrial merely because its raw
    # counts of acidic/disordered residues are smaller.
    background = np.array([
        .08, .02, .05, .07, .04, .07, .025, .05, .06, .095,
        .025, .04, .06, .045, .055, .08, .055, .065, .012, .03,
    ])
    background /= background.sum()
    V[:, 0] = 0
    for k, f in enumerate(filters[1:], 1):
        if len(f['weight']) == 1 and f['pool'] == 'mean':
            expected = background @ np.maximum(f['weight'][0] + f['bias'], 0)
            V[:, 0] -= V[:, k] * expected
    b = np.array([-0.35, -0.60, -1.40, -2.20, -2.20, -2.70])
    return dict(filters=filters, V=V, b=b)
