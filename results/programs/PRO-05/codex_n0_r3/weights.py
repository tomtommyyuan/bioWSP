"""Fixed biochemical filters; no training, data access, or fitted parameters.

All coefficients below are hand chosen.  Scores are independent localization
evidence, not a softmax: a protein can support several compartments at once.
"""

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
COMPARTMENTS = (
    "Cytoplasm", "Nucleus", "Cell membrane", "Endoplasmic reticulum",
    "Mitochondrion", "Golgi apparatus",
)


def _assemble():
    filters, columns, names = [], [], []
    aa_index = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

    def vector(values, default=0.0):
        v = np.full(20, default, dtype=np.float64)
        for letters, value in values.items():
            for aa in letters:
                v[aa_index[aa]] = value
        return v

    def add(name, weight, bias, coefficients, start, end, pool="max"):
        weight = np.asarray(weight, dtype=np.float64)
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        columns.append(np.asarray(coefficients, dtype=np.float64).copy())
        names.append(name)

    def pair(name, weight, bias, coefficients, pool="max"):
        # Never convolve across the artificial join between the two windows.
        width = len(weight)
        for label, base in (("first", 0), ("last", 500)):
            add(name + "/" + label, weight, bias, coefficients,
                base, base + 500 - width + 1, pool)

    def repeated(v, width):
        return np.tile(v, (width, 1))

    def terminal(name, weight, bias, coefficients):
        start = 1000 - len(weight)
        add(name, weight, bias, coefficients, start, start + 1)

    # Weak, centered composition evidence persists in partial records.  Each
    # positive one-residue filter measures abundance; occupancy supplies the
    # subtraction.  Padding therefore contributes exactly zero, not an acid,
    # a hydrophobe, or a fictitious neutral-composition residue.
    occupancy = len(filters)
    add("occupancy", np.ones((1, 20)), 0, np.zeros(6), 0, 1000, "mean")
    composition = (
        ("basic", "KR", .120, (-1.0, 5.5, -1.0, -.5, 2.0, -.5)),
        ("acidic", "DE", .120, (3.0, 1.2, -1.0, 1.0, -4.0, 0.0)),
        ("disorder", "PQS", .200, (.6, 4.2, .2, -.7, -3.5, .5)),
        ("arginine", "R", .055, (-.5, 1.2, -.5, -.5, 4.5, 0.0)),
        ("cysteine", "C", .020, (-2.0, 1.0, 2.0, 1.5, -5.0, .75)),
        ("aliphatic", "ALIVM", .300, (.5, -2.5, 1.2, .5, 3.0, .6)),
        ("glycine", "G", .065, (1.0, .75, -.4, -.25, -1.0, -.1)),
    )
    for name, letters, center, coefficients in composition:
        add("composition/" + name, vector({letters: 1})[None, :], 0,
            coefficients, 0, 1000, "mean")
        columns[occupancy] -= center * np.asarray(coefficients)

    # Insertion-like hydrophobicity, including strong charged-residue and
    # proline penalties.  The scale is deliberately simple, not an estimated
    # amino-acid likelihood table.
    hydro = vector({
        "A": .60, "C": .75, "D": -1.50, "E": -1.50,
        "F": 1.10, "G": -.30, "H": -.60, "I": 1.10,
        "K": -2.00, "L": 1.10, "M": 1.00, "N": -.75,
        "P": -.90, "Q": -.75, "R": -2.00, "S": -.25,
        "T": -.10, "V": 1.00, "W": 1.00, "Y": .65,
    })
    pair("transmembrane21", repeated(hydro / 8, 21), -10.5 / 8,
         (-.70, -.65, 1.05, .42, -.18, .25))
    # Mean pooling rewards several helices, not just the strongest one.
    # Its coefficients account for the approximately 500-position divisor.
    pair("membrane_burden17", repeated(hydro / 6, 17), -7.6 / 6,
         (-4.0, -3.0, 7.0, 4.0, -.8, -3.8), pool="mean")
    # Longer hydrophobic spans favor the plasma membrane over the thinner
    # early-secretory membranes.  This is a preference, not a hard rule.
    pair("long_membrane27", repeated(hydro / 8, 27), -14.5 / 8,
         (-.10, -.10, .40, 0.0, -.10, -.35))

    add("signal_peptide_core", repeated(hydro / 5, 13), -6.7 / 5,
        (-.55, -.65, -.35, .60, -.80, -.25), 0, 34)
    # Hydrophobic h-region, then small residues at the -3/-1 cleavage sites.
    cleavage = np.zeros((22, 20))
    cleavage[:12] = hydro * .16
    cleavage[14] = vector({"ACGST": .8, "V": .35, "P": -.7}, -.4)
    cleavage[16] = vector({"ACGST": .8, "V": .35, "P": -.7}, -.4)
    cleavage[17:] = vector({"DENQST": .06, "ALIVMFWY": -.06,
                            "P": -.25})
    add("signal_peptide_cleavage", cleavage, -2.55,
        (-.30, -.35, -.35, .40, -.60, -.20), 0, 29)

    add("early_signal_anchor", repeated(hydro / 8, 21), -10.5 / 8,
        (-.10, -.10, .20, .35, -.15, .95), 0, 56)
    # A basic cytosolic flank, a relatively short anchor, and a polar luminal
    # flank favor the type-II topology of many Golgi glycosyltransferases.
    anchor = np.zeros((29, 20))
    anchor[:5] = vector({"KR": .55, "DE": -.25})
    anchor[5:23] = hydro * .16
    anchor[23:] = vector({"DSTNQEP": .15, "G": .10,
                         "KR": .04, "ALIVMFWYC": -.14})
    add("short_typeII_anchor", anchor / 1.2, -3.4 / 1.2,
        (-.12, -.18, .35, .65, -.15, 1.70), 0, 40)

    add("tail_anchor", repeated(hydro / 7, 19), -8.0 / 7,
        (-.15, -.20, .10, 1.0, .10, .40), 954, 982)
    # Some mitochondrial outer-membrane proteins have a hydrophobic tail
    # followed by positive residues, instead of an N-terminal presequence.
    tail = np.zeros((27, 20))
    tail[:19] = hydro * .15
    tail[19:] = vector({"KR": .65, "DE": -.80})
    terminal("basic_tail_anchor", tail / 1.2, -2.7 / 1.2,
             (-.10, -.15, .10, .10, 1.50, .05))

    presequence = vector({
        "R": 1.15, "K": .25, "AL": .25, "ST": .15,
        "IVMF": .08, "WY": -.10, "NQ": .03, "C": -.20,
        "G": -.10, "P": -.60, "DE": -1.25, "H": .05,
    })
    add("mitochondrial_presequence", repeated(presequence / 4, 24), -3.2 / 4,
        (-.45, -.10, -.20, -.20, 1.60, -.20), 0, 26)
    # An approximate alpha-helical phase: aliphatic residues on one face,
    # arginine on the other. Sliding the filter also searches helix phase.
    helix_base = vector({"R": .60, "K": .10, "AL": .15, "ST": .12,
                         "DE": -1.15, "P": -.75, "G": -.10,
                         "C": -.15, "FWY": .03})
    amphipathic = repeated(helix_base, 24)
    for j in range(24):
        if j % 7 in (0, 3, 4):
            amphipathic[j] += vector({"ALIMVF": .45, "WY": .15,
                                     "RK": -.15})
        else:
            amphipathic[j] += vector({"R": .70, "K": .30,
                                     "ALIVMF": -.15, "NQ": .08})
    add("mitochondrial_amphipathic_helix", amphipathic / 4, -4.0 / 4,
        (-.40, -.15, -.20, -.15, 1.45, -.15), 0, 32)

    # SLC25 carrier signature: hydrophobic sequence preceding P-x-[DE]-x-x-[KR].
    # These proteins often lack a cleavable presequence. Count signature copies
    # in one window only; the other window provides weak corroboration.
    carrier = np.zeros((16, 20))
    carrier[:10] = hydro * .18
    carrier[10] = vector({"P": 3})
    carrier[12] = vector({"DE": 3})
    carrier[15] = vector({"KR": 3})
    add("mitochondrial_carrier_count", carrier, -9.0,
        np.asarray((-.08, -.12, -.12, -.12, .85, -.10)) * 485,
        0, 485, "mean")
    add("mitochondrial_carrier_last", carrier, -9.0,
        (-.12, -.18, -.12, -.10, .75, -.10), 500, 985)

    basic = vector({"KR": 1.0, "DE": -.7, "H": .1})
    pair("compact_NLS", repeated(basic / 1.6, 6), -3.4 / 1.6,
         (.06, 1.05, -.10, -.10, -.25, -.05))
    broad_basic = vector({"K": 1.0, "R": .85, "DE": -.8, "P": -.1})
    pair("broad_basic_patch", repeated(broad_basic / 3.5, 18), -5.5 / 3.5,
         (-.08, .75, -.05, -.05, .05, -.05))
    bipartite = repeated(vector({"DE": -.3}), 16)
    bipartite[:2] += vector({"KR": 1.2})
    bipartite[12:] += vector({"KR": 1.0})
    pair("bipartite_NLS", bipartite, -4.6,
         (-.03, .45, -.03, -.03, -.08, 0.0))

    low_complexity = vector({"PQS": 1.0, "N": .5, "GT": .3,
                             "E": .25, "RK": .15, "D": .1,
                             "ACIFLMVWY": -.15})
    pair("polar_low_complexity", repeated(low_complexity / 9, 32), -11 / 9,
         (.18, .65, -.10, -.08, -.18, .06))
    rs = repeated(vector({"DE": -.2}), 8)
    for j in range(8):
        rs[j] += vector({"R": 1}) if j % 2 == 0 else vector({"S": 1, "T": .35})
    pair("RS_repeat", rs / 1.5, -5.8 / 1.5,
         (.08, .85, -.08, -.08, -.12, -.05))
    rgg = repeated(vector({"DE": -.3}), 9)
    for j in range(9):
        rgg[j] += (vector({"R": 1, "K": .15}) if j % 3 == 0
                   else vector({"G": .7, "S": .25}))
    pair("RGG_repeat", rgg / 2, -5.0 / 2,
         (.25, .55, -.06, -.05, -.10, -.03))

    # C2H2 DNA-binding zinc fingers. Allow three common H-H spacings;
    # the two templates account for C-x2-C and C-x4-C.
    for cysteine_gap in (2, 4):
        second_c = cysteine_gap + 1
        first_h = second_c + 13
        finger = np.zeros((first_h + 7, 20))
        finger[0] = vector({"C": 2})
        finger[second_c] = vector({"C": 2})
        finger[first_h] = vector({"H": 2})
        finger[first_h + 4:first_h + 7] = vector({"H": 1})
        pair("C2H2_gap" + str(cysteine_gap), finger, -6.5,
             (-.08, 2.5, -.10, -.10, -.15, -.05))

    # RNP1, the conserved aromatic RNA-binding surface of many RRMs.
    rnp1 = np.zeros((8, 20))
    for j, letters in ((0, "KR"), (1, "G"), (2, "FY"), (3, "GA"),
                       (4, "FY"), (5, "VIL"), (7, "FY")):
        rnp1[j] = vector({letters: 1})
    pair("RRM_RNP1", rnp1 / 1.1, -5.9 / 1.1,
         (.30, .90, -.10, -.10, -.12, -.10))

    retention = np.array([vector({"KHR": 1, "Q": .6}),
                          vector({"D": 1, "E": .5}),
                          vector({"E": 1}), vector({"L": 1})])
    terminal("ER_luminal_retention", retention / .8, -3.2 / .8,
             (-.40, -.45, -.35, 4.2, -.40, -.25))
    for name, width, lysines, strength in (
        ("ER_KKxx", 4, (0, 1), 1.25),
        ("ER_KxKxx", 5, (0, 2), 1.15),
    ):
        retrieval = np.zeros((width, 20))
        for j in lysines:
            retrieval[j] = vector({"K": 1})
        terminal(name, retrieval / .3, -1.7 / .3,
                 (0.0, .05, -.10, strength, 0.0, .05))

    pdi = np.array([vector({aa: 1}) for aa in "CGHC"])
    pair("PDI_active_site", pdi / .3, -3.7 / .3,
         (-.10, -.10, -.15, 1.35, -.15, .10))

    caax = np.array([
        vector({"C": 2}), vector({"LIVM": 1, "A": .7}),
        vector({"LIVM": 1, "A": .7}),
        vector({"ACILMQSF": .5, "DEKRP": -.5}),
    ])
    terminal("CaaX_prenylation", caax / .9, -3.6 / .9,
             (.30, -.15, 1.80, .08, -.20, .80))
    cc = repeated(vector({"C": 1}), 2)
    add("Rab_terminal_CC", cc / .3, -1.7 / .3,
        (.15, -.10, .50, .10, -.10, .75), 994, 999)
    cxc = np.zeros((3, 20))
    cxc[0] = cxc[2] = vector({"C": 1})
    terminal("Rab_terminal_CxC", cxc / .3, -1.7 / .3,
             (.15, -.10, .50, .10, -.10, .65))

    # A peroxisomal signal is evidence for a compartment outside all six.
    pts1 = np.array([vector({"SAC": 1, "G": .4, "P": .3}),
                     vector({"KR": 1, "H": .6}),
                     vector({"L": 1, "M": .8, "I": .6})])
    terminal("peroxisomal_PTS1", pts1 / .5, -2.5 / .5,
             (-.65, -.70, -.70, -.70, -1.10, -.70))

    # Combined myristoylation/palmitoylation evidence; glycine alone is weak.
    lipid = np.zeros((8, 20))
    lipid[0] = vector({"M": 1})
    lipid[1] = vector({"G": 2})
    lipid[2:6] += vector({"C": .65, "P": -.3})
    lipid[3:] += vector({"KR": .12})
    lipid[2:] += vector({"DE": -.4})
    add("N_terminal_lipidation", lipid / .8, -3.35 / .8,
        (.12, -.15, .80, .05, -.15, .25), 0, 1)

    # Weak support for cytoskeletal proteins, lamins, and long Golgi tethers.
    coil = np.zeros((28, 20))
    for j in range(28):
        if j % 7 in (0, 3):
            coil[j] = vector({"LIVM": 1, "A": .6, "F": .25,
                              "C": -.2, "P": -1, "DEKR": -.4})
        else:
            coil[j] = vector({"EKRQ": .32, "AL": .08, "S": .1,
                              "D": .15, "P": -.7, "G": -.4})
    pair("coiled_coil", coil / 4, -9.0 / 4,
         (.22, .15, -.05, -.05, -.10, .25))

    # Conserved trafficking-GTPase switch-II motifs. These families are small,
    # so one window suffices and avoids counting duplicated short records.
    for name, pattern, coefficients in (
        ("Rab_switchII", ("W", "D", "T", "A", "G", "Q"),
         (.35, -.12, .35, .12, -.10, .75)),
        ("Arf_switchII", ("W", "D", "VI", "G", "G", "Q"),
         (.30, -.12, .25, .12, -.10, 1.20)),
    ):
        motif = np.array([vector({letters: 1}) for letters in pattern])
        add(name, motif / .2, -5.8 / .2, coefficients, 0, 495)

    # Receptor/channel domain signals remain useful when termini are absent.
    dry = np.zeros((16, 20))
    dry[:13] = hydro * .16
    dry[13] = vector({"DE": 3})
    dry[14] = vector({"R": 3})
    dry[15] = vector({"YFW": 3})
    pair("GPCR_DRY", dry, -9.0,
         (-.10, -.15, 1.30, .10, -.20, 0.0))
    npxxy = np.zeros((20, 20))
    npxxy[:15] = hydro * .16
    npxxy[15] = vector({"N": 3})
    npxxy[16] = vector({"P": 3})
    npxxy[19] = vector({"Y": 3})
    pair("GPCR_NPxxY", npxxy, -9.0,
         (-.08, -.10, .90, .05, -.12, 0.0))
    potassium = np.array([vector({letters: 1})
                          for letters in ("T", "VI", "G", "Y", "G")])
    pair("potassium_selectivity_filter", potassium / .2, -4.8 / .2,
         (-.10, -.10, 1.60, .05, .05, 0.0))

    model = dict(filters=filters, V=np.column_stack(columns),
                 # Approximate annotation-prevalence log odds; these do not
                 # change within-compartment rankings or the AUPRC objective.
                 b=np.array([-.32, -.58, -1.39, -2.20, -2.20, -2.75]))
    return model, tuple(names)


def build(features, classes):
    """Return the fixed model in the requested compartment order."""
    classes = tuple(classes)
    if len(classes) != 6 or set(classes) != set(COMPARTMENTS):
        raise ValueError("Expected the six compartment names specified in TASK.md")
    model, _ = _assemble()
    order = [COMPARTMENTS.index(name) for name in classes]
    model["V"] = model["V"][order]
    model["b"] = model["b"][order]
    return model
