"""Hand-specified protein sorting features; no fitting or external information."""

import numpy as np


AA = "ACDEFGHIKLMNPQRSTVWY"


def build(features, classes):
    filters = []
    columns = []

    def add(name, weight, bias, effects, pool="max", start=0, end=None):
        weight = np.asarray(weight, dtype=float)
        width = len(weight)
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(1001-width if end is None else end)))
        columns.append(np.asarray(effects, dtype=float))

    def composition(name, width, values, threshold, effects, scale=1.,
                    pool="max", start=0, end=None):
        row = np.array([values.get(a, 0.) for a in AA]) * scale / width
        add(name, np.tile(row, (width, 1)), -threshold * scale, effects,
            pool, start, end)

    def motif(name, pattern, effects, start=0, end=None, misses=0.25,
              pool="max", strength=1.):
        # A nonempty entry is a set of acceptable residues; None is a spacer.
        weight = np.zeros((len(pattern), 20))
        count = 0
        for j, allowed in enumerate(pattern):
            if allowed:
                count += 1
                for a in allowed:
                    weight[j, AA.index(a)] = strength
        add(name, weight, -(count-misses)*strength, effects, pool, start, end)

    # Hydrophobic cores: charge and proline interrupt a membrane-spanning helix.
    hydro = dict(zip(AA, [.7, 1.1, -2., -2., 1.35, .2, -.8, 1.45, -2.,
                         1.45, 1.1, -.9, -.9, -.9, -2., -.35, -.15, 1.3, 1., .6]))
    for label, lo, hi in (("first", 0, 500), ("last", 500, 1000)):
        composition("long_TM_"+label, 23, hydro, .60,
                    [-.8, -1., .9, .25, -.25, -.6], 4., start=lo, end=hi-22)
        composition("short_TM_"+label, 17, hydro, .66,
                    [-.2, -.35, .2, .4, -.10, .85], 4., start=lo, end=hi-16)
        composition("TM_density_"+label, 19, hydro, .63,
                    [-2., -3., 5., 3., -.5, -1.], 4.,
                    pool="mean", start=lo, end=hi-18)
        # Very long cores favor the thicker plasma membrane over early secretory membranes.
        composition("very_long_TM_"+label, 27, hydro, .60,
                    [0., 0., .2, -.5, -.1, -.3], 4., start=lo, end=hi-26)
    composition("internal_TM", 23, hydro, .60,
                [-.4, -.4, 1., .15, -.15, .10], 4., start=65, end=478)
    composition("signal_peptide_core", 13, hydro, .65,
                [-.65, -.75, -.35, .85, -1.5, -.35], 4., start=0, end=28)
    composition("early_signal_anchor", 17, hydro, .65,
                [-.2, -.3, .15, .25, -.2, .70], 4., start=20, end=70)
    composition("tail_anchor", 19, hydro, .62,
                [-.2, -.2, .15, .65, .1, .35], 4., start=940, end=982)

    # Mitochondrial presequences prefer Arg, amphipathic helices and few acids.
    transit = dict(A=.5, C=0., D=-2.1, E=-2.1, F=.35, G=-.15,
                   H=.05, I=.15, K=-.15, L=.5, M=.2, N=-.25, P=-.65,
                   Q=-.2, R=1.4, S=.4, T=.25, V=.15, W=.05, Y=.1)
    composition("mitochondrial_presequence", 25, transit, .12,
                [-.45, -.45, -.1, -.1, 2., -.1], 5., start=0, end=8)
    composition("extended_presequence", 32, transit, .15,
                [-.1, -.15, 0., 0., 1.1, 0.], 5., start=5, end=16)
    composition("N_acidic", 28, dict(D=1., E=1.), 0.,
                [.3, .25, 0., 0., -2., 0.], start=0, end=1)
    nonacidic = dict.fromkeys(AA, 1.)
    nonacidic.update(D=-4., E=-4.)
    composition("acid_depleted_presequence", 30, nonacidic, .75,
                [0., 0., -.1, -.1, 1.1, -.1], 4., start=0, end=1)
    composition("N_arginine", 30, dict(R=1., K=.1, D=-.7, E=-.7), .02,
                [0., .1, 0., 0., 2., 0.], 4., start=0, end=8)
    helix = np.zeros((22, 20))
    for j in range(22):
        face = np.cos(2*np.pi*j/3.6)
        for i, a in enumerate(AA):
            value = -1.5 if a in "DE" else (-.7 if a == "P" else 0.)
            if a in "AILMFWV":
                value += .65*max(face, 0.)
            if a == "R":
                value += .9*max(-face, 0.)
            if a == "K":
                value += .5*max(-face, 0.)
            helix[j, i] = value/22*5
    add("amphipathic_presequence", helix, -.35,
        [0., -.1, 0., 0., 1.4, 0.], start=0, end=25)

    # Nuclear import, nucleolar RNA binding, and disordered nuclear proteins.
    basic = dict(K=1., R=1., D=-.8, E=-.8)
    composition("compact_NLS", 5, basic, .58,
                [.05, 1.5, -.1, -.15, .1, -.05], 4.)
    composition("basic_patch", 12, basic, .30,
                [.1, 1.1, -.1, -.1, .05, 0.], 4.)
    composition("long_basic_patch", 25, basic, .22,
                [0., .9, -.1, -.1, -.1, 0.], 4.)
    composition("lysine_rich", 20, dict(K=1., D=-.6, E=-.6), .18,
                [.1, .8, -.05, -.1, -.1, 0.], 4.)
    composition("arginine_glycine_rich", 24, dict(R=1., G=.45, D=-1., E=-1.), .35,
                [0., .65, -.1, -.1, -.3, 0.], 4.)
    composition("serine_arginine_rich", 24, dict(R=1., S=.55, D=-.8, E=-.8), .38,
                [0., .6, -.1, -.1, -.3, 0.], 4.)
    motif("RGG", ["R", "G", "G"], [.1, 10., -.3, -.3, -.5, 0.],
          pool="mean", start=0, end=498, misses=1.)
    motif("RS_repeat", ["RS", "RS", "RS", "RS", "RS", "RS"],
          [0., .7, -.1, -.1, -.1, 0.], misses=1.1)
    motif("bipartite_NLS", ["KR", "KR"]+[None]*10+["KR", "KR", "KR"],
          [0., .9, -.1, -.1, 0., 0.], misses=1.2)
    for gap in (2, 4):
        pat = ["C"]+[None]*gap+["C"]+[None]*12+["H"]+[None]*3+["H"]
        motif("C2H2_zinc_finger_"+str(gap), pat,
              [-.4, 1.7, -.1, -.1, -.2, -.1], misses=.25, strength=4.)
    motif("nuclear_receptor_DNA_binding", ["C", "DE", "GS", "C", "K", "G",
                                               "FY", "FY", "KR", "RS"],
          [-.3, 1.5, -.1, -.1, -.2, -.1], misses=1.2)
    motif("RRM_RNP1", ["KR", "G", "FY", "GA", "FY", "ILV", None, "FY"],
          [.25, .85, -.1, -.1, -.1, 0.], misses=1.1)

    # Weak whole-window evidence remains available for partial sequence records.
    for label, lo, hi in (("first", 0, 500), ("last", 500, 1000)):
        composition("basic_content_"+label, 1, dict(K=1., R=1.), 0.,
                    [1., 4., -1., -1., .3, -.5], pool="mean", start=lo, end=hi)
        composition("acidic_content_"+label, 1, dict(D=1., E=1.), 0.,
                    [2., 2., -1., -1., -.4, .5], pool="mean", start=lo, end=hi)
        composition("disorder_content_"+label, 1, dict(S=1., P=1., Q=.8), 0.,
                    [.4, 2., -.2, -.2, -1., .4], pool="mean", start=lo, end=hi)
        composition("cysteine_content_"+label, 1, dict(C=1.), 0.,
                    [-1., -.5, 4., 1., -1., 1.], pool="mean", start=lo, end=hi)
        composition("aliphatic_content_"+label, 1, dict(A=1., I=1., L=1., V=1.), 0.,
                    [3., -2., 0., 0., 2., -.5], pool="mean", start=lo, end=hi)
        # Center composition against broad mammalian proportions: basic .11,
        # acidic .12, S/P/weighted-Q .20, cysteine .02, and A/I/L/V .31.
        # This cancels a background-length effect: absent padded residues must
        # not look like unusual amino-acid composition in short HPA records.
        expected = (.11*np.array([1., 4., -1., -1., .3, -.5])
                    + .12*np.array([2., 2., -1., -1., -.4, .5])
                    + .20*np.array([.4, 2., -.2, -.2, -1., .4])
                    + .02*np.array([-1., -.5, 4., 1., -1., 1.])
                    + .31*np.array([3., -2., 0., 0., 2., -.5]))
        composition("composition_background_"+label, 1, dict.fromkeys(AA, 1.), 0.,
                    -expected, pool="mean", start=lo, end=hi)

    # ER retention, retrieval, and oxidative protein folding.
    motif("KDEL_family", ["KRHQS", "DNETI", "DE", "L"],
          [-.3, -.3, -.7, 3.5, -.5, .1], start=996, end=997,
          misses=.25, strength=4.)
    motif("KKxx", ["K", "K", None, None],
          [0., .1, -.3, 1.5, 0., .2], start=996, end=997,
          misses=.25, strength=4.)
    motif("KxKxx", ["K", None, "K", None, None],
          [0., .1, -.3, 1.3, 0., .2], start=995, end=996,
          misses=.25, strength=4.)
    motif("ER_thioredoxin_CGHC", list("CGHC"),
          [.1, -.1, -.1, 1.2, -.1, 0.], misses=.25, strength=4.)
    motif("cytochrome_P450_heme_binding", ["F", None, None, "G", None, None,
                                            None, "C", None, "G"],
          [.1, -.2, -.1, 2., .25, -.1], misses=.25, strength=4.)
    motif("ER_UGT_signature", list("HCGWNS"),
          [-.1, -.1, -.1, 1.5, -.1, -.1], misses=1.1)
    motif("N_glycosylation", ["N", "ACDEFGHIKLMNQRSTVWY", "ST"],
          [-.5, -.5, 3., 1., -.5, 2.], pool="mean", start=0, end=498,
          misses=1.)

    # Prenylated small GTPases participate in membrane and Golgi trafficking.
    motif("CaaX", ["C", "AILMV", "AILMV", "ACILMQS"],
          [.25, -.1, 1., .25, -.2, .7], start=996, end=997,
          misses=.25, strength=4.)
    motif("N_myristoylation", ["M", "G", "ACGILMNQSTV", None, None,
                                    "STAGCN", "ACDEFGHIKLMNQRSTVWY"],
          [.15, -.1, .5, 0., -.1, .25], start=0, end=1,
          misses=.25, strength=4.)
    motif("Rab_CC", ["C", "C"],
          [.3, -.1, .6, .2, -.2, 1.2], start=998, end=999,
          misses=.25, strength=4.)
    motif("Rab_CxC", ["C", None, "C"],
          [.3, -.1, .6, .2, -.2, 1.2], start=997, end=998,
          misses=.25, strength=4.)
    motif("Rab_CCxx", ["C", "C", None, None],
          [.3, -.1, .5, .2, -.2, 1.], start=996, end=997,
          misses=.25, strength=4.)
    motif("Rab_switch_II", ["W", "D", "T", "A", "G", "Q", "E"],
          [.5, -.2, .25, .25, -.2, 1.2], misses=1.2)
    motif("ARF_GTPase", list("GLDAAGKT"),
          [.4, -.2, .4, .15, -.2, 2.], misses=1.2)
    motif("mitochondrial_carrier", ["P", None, "DE", None, "LIVAT", "KR",
                                        None, "LRH", "LIVMFY"],
          [-.1, -.2, -.1, -.1, 1.1, -.1], misses=.25, strength=4.)
    # Carriers contain three homologous units. Count their signature in just
    # the first window, so a short record is not counted twice. A coefficient
    # of 500 converts the fixed-window mean to approximately one point per hit.
    motif("mitochondrial_carrier_repeat_density",
          ["P", None, "DE", None, "LIVAT", "KR", None, "LRH", "LIVMFY"],
          [0., 0., 0., 0., 500., 0.], pool="mean", start=0, end=492,
          misses=.25, strength=4.)
    motif("peroxisomal_PTS1", ["SAC", "KR", "LM"],
          [-.5, -.5, -.5, -.4, -.7, -.3], start=997, end=998,
          misses=.25, strength=4.)

    # Coiled coils in golgins and cytoplasmic trafficking machinery.
    coil = np.zeros((28, 20))
    for j in range(28):
        for i, a in enumerate(AA):
            value = -1.2 if a in "PG" else 0.
            if j % 7 in (0, 3):
                value += .9 if a in "LIMAV" else 0.
            else:
                value += .5 if a in "EKQR" else 0.
            coil[j, i] = value/28*4.
    add("coiled_coil", coil, -.8, [.25, .15, -.1, .1, -.1, .65])
    for label, lo, hi in (("first", 0, 500), ("last", 500, 1000)):
        add("coiled_coil_abundance_"+label, coil, -.8,
            [.5, .1, -.1, .1, -.1, 2.], pool="mean", start=lo, end=hi-27)
    # Type-II Golgi enzymes often have a short basic cytosolic N-terminal tail,
    # followed by a membrane anchor shorter than a plasma-membrane helix.
    anchor = np.zeros((27, 20))
    for j in range(27):
        for i, a in enumerate(AA):
            if j < 6:
                anchor[j, i] = .20 if a in "KR" else (-.15 if a in "DE" else 0.)
            elif j < 23:
                anchor[j, i] = 4.*hydro[a]/17
            else:
                anchor[j, i] = -.15 if a in "KR" else 0.
    add("type_II_Golgi_anchor", anchor, -2.8,
        [-.1, -.1, .1, .25, -.1, 1.], start=5, end=70)
    assert len(filters) <= 64
    order = ["Cytoplasm", "Nucleus", "Cell membrane", "Endoplasmic reticulum",
             "Mitochondrion", "Golgi apparatus"]
    rows = [order.index(c) for c in classes]
    V = np.asarray(columns).T
    b = np.array([.3, -.6, -1., -1.7, -1.4, -1.5])
    return dict(filters=filters, V=V[rows], b=b[rows])
