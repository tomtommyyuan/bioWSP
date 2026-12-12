"""Hand-written sequence-sorting model. No data, fitting, or external state."""

import numpy as np


AA = "ACDEFGHIKLMNPQRSTVWY"
COMPARTMENTS = (
    "Cytoplasm", "Nucleus", "Cell membrane", "Endoplasmic reticulum",
    "Mitochondrion", "Golgi apparatus",
)


def _make_model(classes):
    filters, columns, names = [], [], []

    def row(values=None, default=0.0):
        result = np.full(20, default, dtype=np.float64)
        for residues, value in (values or {}).items():
            for residue in residues:
                result[AA.index(residue)] = value
        return result

    def add(name, weight, bias, effects, start=0, end=None, pool="max"):
        weight = np.asarray(weight, dtype=np.float64)
        if weight.ndim == 1:
            weight = weight[None, :]
        filters.append({
            "weight": weight,
            "bias": float(bias),
            "pool": pool,
            "start": int(start),
            "end": int(1001 - len(weight) if end is None else end),
        })
        columns.append(np.asarray(effects, dtype=np.float64))
        names.append(name)

    def stretch(name, width, prop, threshold, scale, effects,
                start=0, end=None, pool="max"):
        add(name, np.tile(prop / scale, (width, 1)),
            -threshold / scale, effects, start, end, pool)

    def motif(name, width, sites, effects, start=0, end=None, pool="max"):
        # Wildcards have zero weights, including when the input is padding.
        # A missing or wrong required residue cannot complete an exact motif.
        weight = np.zeros((width, 20), dtype=np.float64)
        for position, residues in sites.items():
            weight[position] = row({residues: 1.0}, default=-1.0)
        add(name, weight, -(len(sites) - 0.5), effects, start, end, pool)

    # Six modest, distributed composition preferences. Shift each signed
    # residue table above zero before the ReLU, and subtract the shift using
    # occupancy. This exactly preserves signed residue scores, including on
    # padded records. It does not pretend to normalize by unknown true length.
    composition = [
        row({"DE": 2.0, "G": 0.6, "K": 0.4, "R": -0.2,
             "C": -2.8, "FWY": -0.5, "ILV": -0.4, "A": 0.2,
             "ST": 0.1, "NQ": 0.2}) - 0.15,
        row({"K": 3.0, "R": 3.0, "P": 2.0, "S": 1.7, "Q": 2.0,
             "G": 0.3, "N": 0.8, "D": 0.2, "E": 0.5, "A": -0.8,
             "C": -1.0, "F": -2.0, "W": -3.0, "Y": -1.0,
             "I": -2.0, "L": -1.4, "M": -1.0, "V": -1.8,
             "T": 0.5, "H": 0.5}) - 0.25,
        row({"ILVM": 3.0, "C": 0.7, "FWY": 2.0, "P": -0.3,
             "DE": -2.0, "KR": -1.0, "S": -0.8, "NQ": -1.0,
             "G": -0.3, "A": 0.8, "T": 0.1}) - 0.12,
        row({"L": 2.1, "A": 0.6, "I": 0.8, "V": 0.4, "M": 0.6,
             "F": 1.2, "W": 1.6, "Y": 0.8, "C": 3.0,
             "R": -0.9, "K": -0.6, "P": -0.5, "N": 0.5,
             "G": -0.5}) - 0.35,
        row({"A": 3.0, "R": 1.8, "K": 1.0, "I": 1.4, "L": 1.0,
             "M": 0.7, "V": 1.2, "F": 0.5, "W": -0.5, "Y": -0.6,
             "C": -3.0, "P": -2.0, "S": -1.6, "Q": -1.0,
             "N": -0.5, "DE": -0.2, "G": -0.3, "T": -0.3}) - 0.20,
        row({"L": 0.5, "A": 0.2, "I": -0.2, "V": -0.2, "M": 0.1,
             "F": -0.1, "W": 0.6, "Y": 0.1, "C": 1.4, "P": 1.1,
             "S": 0.6, "T": 0.6, "Q": 1.0, "E": 0.3, "D": 0.2,
             "KR": -0.6, "G": 0.3, "N": 0.3}) - 0.25,
    ]
    shifts = np.array([min(0.0, float(p.min())) for p in composition])
    add("observed-residue occupancy", np.ones(20), 0.0, shifts, pool="mean")
    for i, prop in enumerate(composition):
        effects = np.zeros(6)
        effects[i] = 1.0
        add("composition: " + COMPARTMENTS[i], prop - shifts[i], 0.0,
            effects, pool="mean")

    # A membrane-core propensity, with explicit penalties for buried charges
    # and helix breakers. Widths distinguish short anchors from long bilayer
    # spans; all numbers below are qualitative biophysical choices.
    hydro = row({
        "A": 0.30, "C": 0.45, "D": -1.10, "E": -1.10,
        "F": 0.90, "G": -0.10, "H": -0.70, "I": 1.00,
        "K": -1.30, "L": 1.00, "M": 0.75, "N": -0.75,
        "P": -0.80, "Q": -0.75, "R": -1.30, "S": -0.40,
        "T": -0.15, "V": 0.85, "W": 0.65, "Y": 0.30,
    })
    stretch("membrane core, 19", 19, hydro, 8.0, 4.0,
            (-1.15, -1.60, 0.75, 0.65, -0.45, 0.15))
    stretch("long membrane span, 25", 25, hydro, 11.25, 5.0,
            (-0.35, -0.50, 1.60, 0.20, -0.30, -0.45))
    # Only the first window: the duplicated N terminus in the last window
    # must not turn a cleavable signal peptide into an internal anchor.
    stretch("internal span in first window", 19, hydro, 8.0, 4.0,
            (-0.45, -0.65, 1.35, 0.35, -0.10, 0.10), 60, 482)
    stretch("span near record C end", 19, hydro, 8.0, 4.0,
            (-0.30, -0.50, 0.90, 0.35, -0.05, 0.15), 900, 982)
    stretch("N signal-peptide hydrophobic core", 11, hydro, 5.25, 3.0,
            (-0.55, -0.70, -0.20, 0.95, -0.35, 0.40), 3, 35)
    stretch("early short signal anchor", 17, hydro, 6.6, 4.0,
            (-0.20, -0.40, 0.30, 0.30, -0.20, 0.50), 8, 47)
    stretch("slightly later short anchor", 17, hydro, 6.6, 4.0,
            (-0.15, -0.30, 0.50, 0.25, -0.15, 0.55), 35, 84)

    type_ii = np.zeros((27, 20))
    type_ii[:7] = row({"KR": 0.80, "DE": -0.70}, default=-0.20)
    type_ii[7:] = hydro / 4.0
    add("basic cytosolic flank before early anchor", type_ii, -3.2,
        (-0.30, -0.40, 0.45, 0.40, -0.20, 1.30), 0, 65)

    tail = np.zeros((32, 20))
    tail[:22] = hydro / 4.0
    tail[22:] = row({"KR": 0.40, "DE": -0.10})
    add("C-terminal tail anchor", tail, -2.4,
        (-0.25, -0.50, 0.40, 0.85, 0.15, 0.45), 968, 969)
    stretch("short membrane core, 17", 17, hydro, 6.6, 4.0,
            (-0.50, -0.60, 0.10, 0.50, -0.15, 0.90))
    stretch("membrane-span density", 19, hydro, 8.0, 4.0,
            (-1.0, -1.4, 4.0, 1.6, 0.4, 0.3), pool="mean")

    # Mitochondrial presequences are amphipathic, Arg/Ala/Leu enriched and
    # acid poor, rather than uniformly hydrophobic secretory signal peptides.
    mts = row({"R": 0.90, "K": 0.30, "L": 0.30, "A": 0.25,
               "I": 0.20, "M": 0.20, "V": 0.10, "F": 0.10,
               "ST": 0.10, "H": 0.05, "G": -0.10, "C": -0.10,
               "DE": -1.10, "P": -0.45})
    stretch("N mitochondrial presequence", 24, mts, 3.0, 3.0,
            (-0.25, -0.30, -0.30, -0.35, 1.45, -0.30), 0, 22)
    stretch("short N mitochondrial presequence", 16, mts, 2.8, 3.0,
            (-0.10, -0.15, -0.10, -0.15, 0.65, -0.10), 0, 18)

    amphipathic = np.zeros((19, 20))
    hydrophobic_face = {0, 3, 4, 7, 10, 11, 14, 17, 18}
    for j in range(19):
        if j in hydrophobic_face:
            amphipathic[j] = row({"ALIMVF": 0.70, "WY": 0.30,
                                  "R": 0.05, "DE": -1.0,
                                  "P": -0.70, "G": -0.20}) / 3.0
        else:
            amphipathic[j] = row({"R": 0.90, "K": 0.45,
                                  "STNQH": 0.15, "DE": -1.0,
                                  "P": -0.70, "ILVFWY": -0.15}) / 3.0
    add("N amphipathic mitochondrial helix", amphipathic, -1.4,
        (-0.10, -0.20, -0.10, -0.15, 0.80, -0.15), 0, 27)
    stretch("acidic patch near N end", 12, row({"DE": 1.0}), 2.0, 3.0,
            (0.12, 0.08, 0.0, 0.0, -0.45, 0.0), 0, 35)
    # A weaker distributed feature preserves some evidence on partial records.
    stretch("distributed Arg/aliphatic acid-poor patch", 24, mts, 4.2, 3.0,
            (-0.05, 0.05, -0.10, -0.10, 0.35, -0.10))
    motif("mitochondrial carrier signature", 8,
          {0: "P", 2: "DE", 4: "LIVAT", 5: "KR", 7: "LRH"},
          (-0.05, -0.10, 0.05, -0.10, 1.10, -0.10))

    # Nuclear import and nucleic-acid-binding / disordered sequence features.
    basic = row({"KR": 1.0, "DE": -0.80})
    stretch("compact basic NLS", 6, basic, 2.7, 2.0,
            (-0.20, 1.10, -0.10, -0.20, -0.45, -0.10))
    stretch("extended basic NLS", 12,
            row({"KR": 1.0, "DE": -0.70}, default=-0.06), 4.2, 3.0,
            (-0.10, 0.90, -0.10, -0.15, -0.25, -0.10))
    bipartite = np.tile(row({"DE": -0.03}), (17, 1))
    bipartite[:3] = row({"KR": 0.50}, default=-0.25)
    bipartite[12:] = row({"KR": 0.50}, default=-0.25)
    add("bipartite basic NLS", bipartite, -1.4,
        (-0.05, 0.65, -0.05, -0.10, -0.15, -0.05))
    motif("RGG repeat density", 3, {0: "R", 1: "G", 2: "G"},
          (15.0, 45.0, -5.0, -5.0, -4.0, 0.0), pool="mean")
    stretch("Arg/Gly-rich RNA-binding patch", 12,
            row({"R": 0.90, "G": 0.40, "K": 0.10, "SQ": 0.05,
                 "P": -0.05, "DE": -0.60, "ILVMFWY": -0.35}),
            3.0, 3.0, (0.12, 0.70, -0.10, -0.15, -0.20, -0.05))
    stretch("Ser/Pro-rich regulatory patch", 20,
            row({"ST": 0.65, "P": 1.0, "Q": 0.20, "KR": 0.10,
                 "ILVFMWY": -0.40}),
            6.5, 5.0, (0.10, 0.80, -0.15, -0.20, -0.50, 0.15))
    stretch("Gln-rich low-complexity patch", 20,
            row({"Q": 1.0, "N": 0.45, "S": 0.15, "P": 0.10},
                default=-0.10),
            5.0, 5.0, (0.05, 0.60, -0.10, -0.10, -0.30, 0.15))
    stretch("acidic soluble patch", 20, row({"DE": 1.0, "KR": -0.60}),
            6.0, 5.0, (0.60, 0.35, -0.10, 0.0, -0.25, 0.25))
    motif("C2H2 finger, C-X2-C", 21,
          {0: "C", 3: "C", 16: "H", 20: "H"},
          (-0.20, 1.80, -0.25, -0.45, -0.35, -0.20))
    motif("C2H2 finger, C-X4-C", 23,
          {0: "C", 5: "C", 18: "H", 22: "H"},
          (-0.20, 1.80, -0.25, -0.45, -0.35, -0.20))
    stretch("basic-cluster density", 6, basic, 2.7, 2.0,
            (-1.0, 7.0, -0.5, -0.5, -1.0, -0.5), pool="mean")
    motif("RRM RNP1 octamer", 8,
          {0: "KR", 1: "G", 2: "FY", 3: "GA", 4: "FY",
           5: "VIL", 7: "FY"},
          (0.45, 1.0, -0.15, -0.15, -0.15, -0.10))
    motif("Walker A nucleotide-binding loop", 8,
          {0: "AG", 5: "G", 6: "K", 7: "ST"},
          (0.55, -0.10, 0.0, 0.0, 0.20, 0.10))
    motif("DEAD-box helicase core", 5,
          {0: "LIVMF", 1: "D", 2: "E", 3: "A", 4: "D"},
          (0.30, 0.45, -0.05, -0.05, 0.10, -0.05))

    # ER retrieval: these are anchored to the record end and are evidence,
    # never a requirement. Absence of a retention motif carries no penalty.
    motif("terminal KDEL-family retrieval", 4,
          {0: "KRHQ", 1: "DE", 2: "E", 3: "L"},
          (-0.30, -0.35, -0.25, 5.0, -0.40, -0.25), 996, 997)
    motif("terminal KKxx retrieval", 4, {0: "K", 1: "K"},
          (-0.10, -0.05, -0.10, 2.8, -0.15, -0.10), 996, 997)
    motif("terminal KxKxx retrieval", 5, {0: "K", 2: "K"},
          (-0.10, -0.05, -0.10, 2.5, -0.15, -0.10), 995, 996)
    motif("early arginine retrieval cluster", 4, {0: "R", 1: "R", 3: "R"},
          (0.0, 0.05, 0.0, 0.65, 0.0, 0.0), 0, 35)

    cleavage = np.zeros((22, 20))
    cleavage[:14] = hydro / 4.0
    cleavage[18] = row({"AGSTC": 0.50, "P": -0.40})
    cleavage[20] = row({"AGSC": 0.50, "P": -0.40})
    cleavage[21] = row({"P": -0.80})
    add("signal core and small cleavage-site residues", cleavage, -2.2,
        (-0.15, -0.20, -0.10, 0.65, -0.20, 0.15), 0, 24)
    motif("thioredoxin/PDI active-site Cys pair", 4,
          {0: "C", 1: "GP", 2: "HYFW", 3: "C"},
          (0.15, -0.10, 0.0, 0.80, 0.10, 0.05))
    motif("N-glycosylation sequon density", 3,
          {0: "N", 1: AA.replace("P", ""), 2: "ST"},
          (-3.0, -3.0, 8.0, 10.0, -3.0, 8.0), pool="mean")
    stretch("local cysteine enrichment", 32,
            row({"C": 1.0}, default=-0.03), 2.0, 2.0,
            (-0.25, 0.15, 0.25, 0.45, -0.50, 0.10))

    # Golgi proteins include short early anchors, extended coiled-coil tethers,
    # and prenylated trafficking proteins. Each is only a modest separate cue.
    stalk = np.zeros((32, 20))
    stalk[:18] = hydro / 4.0
    stalk[18:] = row({"STPGQ": 0.12, "DE": 0.04,
                     "ILVMFWY": -0.10})
    add("early anchor followed by polar flexible stalk", stalk, -2.8,
        (-0.10, -0.15, 0.10, 0.20, -0.10, 0.90), 8, 75)

    coiled = np.zeros((28, 20))
    for j in range(28):
        if j % 7 in (0, 3):
            coiled[j] = row({"LIMV": 0.80, "A": 0.45,
                             "EQKR": -0.05, "GP": -0.90}) / 5.0
        else:
            coiled[j] = row({"EKRQ": 0.40, "A": 0.20,
                             "L": 0.05, "GP": -0.90,
                             "FWY": -0.20}) / 5.0
    add("coiled-coil heptad pattern", coiled, -1.4,
        (0.10, 0.15, -0.10, 0.05, -0.20, 0.60))

    motif("Rab-like CC near C end", 2, {0: "C", 1: "C"},
          (0.10, -0.20, 0.65, 0.0, -0.25, 1.25), 995, 999)
    motif("Rab-like CxC near C end", 3, {0: "C", 2: "C"},
          (0.10, -0.20, 0.65, 0.0, -0.25, 1.25), 995, 998)
    caax_sites = {0: "C", 1: "ACFILMVST", 2: "ILMV",
                  3: "ACFLMQSTV"}
    motif("terminal CaaX prenylation", 4, caax_sites,
          (0.20, -0.25, 2.2, -0.20, -0.40, 0.70), 996, 997)

    myristoyl = np.zeros((6, 20))
    myristoyl[0] = row({"M": 0.50}, default=-0.50)
    myristoyl[1] = row({"G": 1.50}, default=-1.50)
    myristoyl[2:5] = row({"DE": -0.30, "P": -0.30})
    myristoyl[5] = row({"STAGCN": 0.50}, default=-0.30)
    add("N-myristoylation-compatible start", myristoyl, -2.0,
        (0.10, -0.10, 0.80, -0.05, -0.10, 0.25), 0, 1)
    stretch("N cysteine-rich lipid-anchor region", 12,
            row({"C": 0.70, "GKR": 0.10}), 1.2, 1.0,
            (0.0, -0.05, 0.60, 0.10, -0.15, 0.30), 0, 8)

    basic_caax = np.zeros((20, 20))
    basic_caax[:16] = row({"KR": 0.20, "DE": -0.20})
    for position, residues in caax_sites.items():
        basic_caax[16 + position] = row({residues: 1.20}, default=-1.20)
    add("basic flank and terminal prenylation box", basic_caax, -4.1,
        (0.0, -0.40, 0.80, -0.10, -0.20, 0.10), 980, 981)

    motif("terminal peroxisomal PTS1", 3,
          {0: "SAC", 1: "KRH", 2: "LM"},
          (-0.60, -1.0, -0.40, -0.50, -1.0, -0.40), 997, 998)
    motif("hydrophobic-flanked glycosyltransferase DxD", 5,
          {0: "LIVMF", 1: "D", 3: "D", 4: "LIVMF"},
          (0.05, 0.0, 0.0, 0.10, 0.05, 0.50))
    motif("C-region Yxx-hydrophobic sorting motif", 4,
          {0: "Y", 3: "FILMV"},
          (0.0, -0.10, 0.35, 0.0, -0.05, 0.35), 970, 997)
    motif("C-region acidic dileucine sorting motif", 6,
          {0: "DE", 4: "L", 5: "LI"},
          (0.0, -0.05, 0.35, 0.05, -0.05, 0.60), 950, 995)

    # Independent heads permit dual localization. Biases set rough operating
    # points only; they have no effect on within-compartment AUPRC rankings.
    V = np.stack(columns, axis=1)
    b = np.array([-0.05, -0.35, -1.25, -1.65, -1.45, -1.90])
    order = [COMPARTMENTS.index(name) for name in classes]
    assert len(filters) == 58
    return {"filters": filters, "V": V[order], "b": b[order]}, names


def build(features, classes):
    """Return fixed filters and independent scores in the supplied class order."""
    return _make_model(classes)[0]
