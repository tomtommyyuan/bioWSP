"""A deterministic, hand-specified sequence model; no fitted parameters.

The output order is Cytoplasm, Nucleus, Cell membrane, Endoplasmic
reticulum, Mitochondrion, Golgi apparatus. All motif strengths and output
coefficients below are biological heuristics, not estimates from data.
"""

import numpy as np


AA = "ACDEFGHIKLMNPQRSTVWY"
COMPARTMENTS = (
    "Cytoplasm", "Nucleus", "Cell membrane", "Endoplasmic reticulum",
    "Mitochondrion", "Golgi apparatus",
)


def _model():
    filters, columns, names = [], [], []

    def row(values, default=0.0):
        return np.array([values.get(a, default) for a in AA], dtype=np.float64)

    def add(name, weight, bias, outputs, start=0, end=None, pool="max"):
        weight = np.asarray(weight, dtype=np.float64)
        if end is None:
            end = 1001 - weight.shape[0]
        filters.append(dict(weight=weight, bias=float(bias), pool=pool,
                            start=int(start), end=int(end)))
        columns.append(np.array(outputs, dtype=np.float64))
        names.append(name)

    def stretch(name, width, values, threshold, scale, outputs,
                start=0, end=None, pool="max"):
        add(name, np.tile(row(values), (width, 1)) / scale,
            -threshold / scale, outputs, start, end, pool)

    def motif(name, width, sites, outputs, start=0, end=None, pool="max",
              gain=1.0):
        # Every constrained site must match. A complete match activates to gain.
        weight = np.zeros((width, 20), dtype=np.float64)
        for pos, letters in sites.items():
            for a in letters:
                weight[pos, AA.index(a)] = 2.0 * gain
        add(name, weight, -(2 * len(sites) - 1) * gain,
            outputs, start, end, pool)

    # A membrane-spanning helix needs a sustained hydrophobic core, with large
    # costs for charges and proline. Separate windows never join the two ends.
    hydro = dict(A=.75, C=.9, D=-1.8, E=-1.8, F=1., G=.1, H=-.7,
                 I=1., K=-2., L=1., M=1., N=-.8, P=-1., Q=-.8,
                 R=-2., S=-.1, T=.05, V=1., W=.8, Y=.45)
    stretch("TM21 first", 21, hydro, 10., 4.,
            (-.75, -.70, .95, .45, .05, .20), 0, 480)
    stretch("TM21 last", 21, hydro, 10., 4.,
            (-.65, -.65, .95, .45, .05, .15), 500, 980)
    stretch("TM15 first", 15, hydro, 7., 4.,
            (-.18, -.18, .30, .12, .04, .45), 0, 486)
    stretch("TM15 last", 15, hydro, 7., 4.,
            (-.18, -.18, .30, .12, .04, .40), 500, 986)
    stretch("TM27 first", 27, hydro, 13., 5.,
            (-.20, -.20, .30, -.08, -.12, -.35), 0, 474)
    stretch("TM27 last", 27, hydro, 13., 5.,
            (-.20, -.20, .30, -.08, -.12, -.35), 500, 974)
    stretch("TM beyond leader", 21, hydro, 10., 4.,
            (-.35, -.35, .65, .12, .08, .12), 60, 480)

    # Mean helix activations provide a soft measure of membrane-helix burden.
    # A copy in each window treats the two supplied ends symmetrically.
    stretch("TM burden first", 21, hydro, 10., 4. / 20.,
            (-.25, -.25, .55, .10, .14, -.16), 0, 480, "mean")
    stretch("TM burden last", 21, hydro, 10., 4. / 20.,
            (-.25, -.25, .55, .10, .14, -.16), 500, 980, "mean")

    # Signal peptides are shared by secreted and membrane proteins. Thus this
    # early helix supports ER entry but offsets a helix-only cell-surface call.
    stretch("early signal core", 17, hydro, 7.5, 4.,
            (-.75, -.70, -1.10, .85, -1.35, .08), 0, 34)

    # Hydrophobic signal core followed by a small-residue cleavage region.
    w = np.zeros((27, 20))
    w[:16] = row(hydro) * .65
    for p in (23, 25):
        w[p] = row({a: 1.3 for a in "ACGST"}, default=-.7)
    w[26] = row({"P": -1., "D": .2, "E": .2, "Q": .2, "N": .2})
    add("signal cleavage context", w / 3., -8.2 / 3.,
        (-.30, -.30, -.25, .60, -.20, -.12), 0, 25)

    # A basic cytosolic N-tail followed by a signal anchor is common among
    # type-II Golgi enzymes. Contributions are deliberately also shared by ER.
    w = np.zeros((32, 20))
    w[:7] = row({"K": .65, "R": .65, "D": -.35, "E": -.35})
    w[9:29] = row(hydro) * .7
    add("early type II anchor", w / 4., -8. / 4.,
        (-.35, -.35, .22, .38, -.12, 1.05), 0, 61)

    # A shorter anchor with a polar exit is especially compatible with Golgi
    # membranes; this is a weak architectural cue, not a specific address tag.
    w = np.zeros((30, 20))
    w[:5] = row({"K": .55, "R": .55, "D": -.3, "E": -.3})
    w[6:22] = row(hydro) * .7
    w[24:] = row({a: .32 for a in "NQSTDE"}, default=-.12)
    add("short early anchor with polar exit", w / 3., -7.5 / 3.,
        (-.16, -.16, .04, .12, -.08, .70), 0, 71)

    # Tail anchors occur in ER, Golgi and mitochondrial outer membranes.
    stretch("terminal membrane anchor", 19, hydro, 8., 4.,
            (-.25, -.25, .42, .62, .20, .32), 949, 982)
    stretch("long terminal anchor", 27, hydro, 13., 5.,
            (-.08, -.08, .30, -.08, -.08, -.15), 947, 974)

    # Luminal ER retrieval, including common KDEL-like variants.
    w = np.zeros((4, 20))
    w[0] = row(dict(K=1., R=1., H=1., Q=.65, A=.5, D=.5))
    w[1] = row(dict(D=1., E=.85, T=.8))
    w[2] = row(dict(E=1., D=.8))
    w[3] = row(dict(L=1., F=.75))
    add("terminal KDEL family", w / .8, -3.2 / .8,
        (-.35, -.45, -.40, 3.5, -.40, -.25), 996, 997)
    motif("terminal KKxx retrieval", 4, {0: "K", 1: "K"},
          (-.10, .05, -.15, 1.20, -.10, .15), 996, 997)
    motif("terminal KxKxx retrieval", 5, {0: "K", 2: "K"},
          (-.10, .05, -.15, 1.10, -.10, .15), 995, 996)
    motif("PDI active-site context", 6,
          {0: "FWY", 1: "C", 2: "GPA", 3: "HK", 4: "C", 5: "KQR"},
          (-.12, -.20, -.10, 2.0, .05, .10))

    # Motif density is modest evidence: glycosylation requires ER access, and
    # N-X-S/T motifs alone do not establish that they are actually glycosylated.
    motif("N glycosylation opportunity", 3,
          {0: "N", 1: AA.replace("P", ""), 2: "ST"},
          (-.10, -.05, .24, .18, -.12, .23), pool="mean", gain=100.)
    motif("CxxC density", 4, {0: "C", 3: "C"},
          (-.05, .03, .10, .16, .08, .08), pool="mean", gain=200.)
    stretch("local cysteine cluster", 32,
            {a: (1. if a == "C" else -.025) for a in AA}, 3., 3.,
            (-.10, .05, .28, .22, -.12, .10))

    # Composition is centered against rough, hand-specified human-protein
    # background fractions. Occupancy centering avoids interpreting zero
    # padding as an unusual amino-acid composition. No length is inferred.
    occupancy = len(filters)
    add("occupied fraction", np.ones((1, 20)), 0., (0.,) * 6, pool="mean")

    def composition(name, letters, gain, background, outputs):
        add(name, row({a: gain for a in letters})[None, :], 0.,
            outputs, pool="mean")
        columns[occupancy] -= gain * background * np.array(outputs)

    composition("basic composition", "KR", 5., .115,
                (-.30, .95, -.10, -.10, .05, -.03))
    composition("arginine composition", "R", 10., .055,
                (-.08, .22, -.04, -.12, .65, -.06))
    composition("lysine composition", "K", 10., .060,
                (.12, .12, -.03, -.02, -.38, -.02))
    composition("acidic composition", "DE", 5., .120,
                (.30, .17, -.25, -.12, -.60, .04))
    composition("flexible polar composition", "SPQG", 3., .260,
                (.10, .60, -.20, -.12, -.30, .08))
    composition("bulky hydrophobic composition", "ILVFWY", 4., .285,
                (.28, -.40, .12, .08, .28, -.08))
    composition("cysteine composition", "C", 12., .023,
                (-.18, -.10, .45, .48, -.32, .20))

    # Classical and nonclassical nuclear import / nucleic-acid binding.
    basic = {a: (1. if a in "KR" else -.25) for a in AA}
    stretch("compact basic NLS", 4, basic, 2., 2.,
            (-.10, 1.10, .01, -.06, -.16, .02))
    stretch("extended basic NLS", 9, basic, 4.25, 3.,
            (-.12, 1.05, .02, -.08, -.22, .02))
    w = np.zeros((18, 20))
    w[:3] = row({"K": 1., "R": 1.}, default=-.12)
    w[13:] = row({"K": 1., "R": 1.}, default=-.12)
    w[3:13] = row({"D": -.10, "E": -.10})
    add("bipartite NLS", w / 2.5, -4.65 / 2.5,
        (-.10, 1.0, 0., -.08, -.18, 0.))
    stretch("lysine-rich patch", 7,
            {a: (1. if a == "K" else .4 if a == "R" else -.25) for a in AA},
            3., 3., (-.08, .65, 0., -.04, -.32, 0.))
    stretch("basic patch density", 4, basic, 2., 2. / 30.,
            (-.04, .40, 0., -.03, -.08, 0.), pool="mean")

    w = np.zeros((8, 20))
    for p in range(8):
        w[p] = row({"R": 1., "K": .2} if p % 2 == 0
                   else {"S": 1., "T": .5}, default=-.2)
    add("arginine serine repeat", w / 2.5, -5.5 / 2.5,
        (-.05, 1.35, -.05, -.08, -.18, 0.))
    w = np.zeros((9, 20))
    for p in range(9):
        w[p] = row({"R": 1., "K": .1} if p % 3 == 0
                   else {"G": 1., "A": .2}, default=-.15)
    add("RGG RNA-binding repeat", w / 2., -7. / 2.,
        (.15, 1.15, -.06, -.06, -.15, 0.))

    # Two common C2H2 spacings; the last histidine may be 3--5 residues away.
    for gap in (2, 4):
        c2, h1 = gap + 1, gap + 14
        width = h1 + 7
        w = np.zeros((width, 20))
        w[0, AA.index("C")] = 2.
        w[c2, AA.index("C")] = 2.
        w[h1, AA.index("H")] = 2.
        w[h1 + 4:h1 + 7, AA.index("H")] = 2.
        add("C2H2 finger spacing " + str(gap), w, -7.,
            (-.08, 1.65, -.08, -.08, -.16, -.03))
    motif("RRM RNP1", 8,
          {0: "KR", 1: "G", 2: "FY", 3: "GA", 4: "FY", 5: "VIL", 7: "FY"},
          (.25, 1.20, -.10, -.10, -.15, -.03))
    motif("AT hook core", 5, {0: "P", 1: "R", 2: "G", 3: "R", 4: "P"},
          (-.05, 1.60, -.08, -.08, -.12, -.03))
    stretch("acidic serine-rich region", 24,
            {a: (.75 if a in "DESP" else .35 if a in "QG" else -.30) for a in AA},
            5., 6., (.05, .38, -.10, -.08, -.15, .04))
    stretch("glutamine-rich region", 15,
            {a: (1. if a == "Q" else .25 if a == "N" else -.15) for a in AA},
            5., 6., (.04, .48, -.05, -.05, -.10, .02))

    # Mitochondrial presequences combine arginine, helix-compatible residues,
    # and a shortage of acidic residues. Lysine alone is much weaker evidence.
    mts = dict(A=.55, C=-.2, D=-2., E=-2., F=.10, G=-.10, H=.10,
               I=.20, K=.20, L=.55, M=.50, N=.05, P=-1.2, Q=.10,
               R=1.4, S=.35, T=.25, V=.25, W=-.1, Y=-.1)
    stretch("mitochondrial presequence", 24, mts, 4.5, 4.,
            (-.28, -.18, -.15, -.20, 1.90, -.12), 0, 22)
    stretch("short mitochondrial presequence", 16, mts, 3.8, 3.5,
            (-.12, -.08, -.08, -.08, .80, -.06), 0, 18)
    w = np.zeros((19, 20))
    for p in range(19):
        # A 100-degree rotation per residue approximates an alpha helix.
        if np.cos(np.deg2rad(100. * p)) > 0.:
            values = {a: .8 for a in "AILVMF"}
            values.update(C=.35, W=.35, Y=.15, R=-.35, K=-.45,
                          D=-1.6, E=-1.6, P=-1.2)
        else:
            values = dict(R=1., K=.2, S=.25, T=.25, N=.1, Q=.1,
                          D=-1.6, E=-1.6, P=-1.2)
            # An amphipathic helix has a polar face, whereas a signal peptide
            # can be hydrophobic around its entire circumference.
            values.update({a: -.6 for a in "AILVMFWY"})
        w[p] = row(values)
    add("amphipathic import helix", w / 4., -3. / 4.,
        (-.10, -.08, -.08, -.08, .85, -.05), 0, 27)
    stretch("acid-poor arginine leader", 32,
            {a: (-2. if a in "DE" else -.8 if a == "P" else .65 if a == "R"
                 else .15 if a in "ALST" else .05 if a == "K" else 0.) for a in AA},
            1.5, 4., (-.08, -.05, -.05, -.06, .42, -.03), 0, 12)
    stretch("acidic N-terminal patch", 12,
            {a: (.8 if a in "DE" else 0.) for a in AA}, 2.4, 3.,
            (.03, .03, 0., 0., -.38, 0.), 0, 29)

    # Internal carrier motifs remain useful when an import presequence is
    # absent, as in many SLC25 proteins and incomplete sequence records.
    for extra_basic in (False, True):
        width = 18 if extra_basic else 16
        w = np.zeros((width, 20))
        w[:10] = row(hydro) * .25
        for p, letters in ((10, "P"), (12, "DE"), (15, "KR")):
            w[p] = row({a: 2. for a in letters})
        if extra_basic:
            w[17] = row({"K": 2., "R": 2.})
        threshold = 8.5 if extra_basic else 6.5
        add("mitochondrial carrier " + ("extended" if extra_basic else "core"),
            w / 1.5, -threshold / 1.5,
            (-.08, -.12, -.20, -.18, 1.40 if extra_basic else .85, -.16))
    motif("c-type cytochrome heme motif", 5, {0: "C", 3: "C", 4: "H"},
          (-.18, -.25, -.18, -.18, 2.6, -.15))

    # Lipid attachment supports peripheral membrane proteins lacking a TM.
    motif("terminal CaaX prenylation", 4,
          {0: "C", 1: "AILVM", 2: "AILVM", 3: "ACMSQLF"},
          (.18, .08, 1.65, -.08, -.12, .40), 996, 997)
    motif("terminal Rab CC", 2, {0: "C", 1: "C"},
          (.14, -.10, .72, .08, -.12, 1.10), 998, 999)
    motif("terminal Rab CxC", 3, {0: "C", 2: "C"},
          (.14, -.10, .65, .08, -.12, 1.0), 997, 998)
    motif("N myristoylation context", 7,
          {0: "M", 1: "G", 2: "ACGNSTV", 5: "ACGST"},
          (.10, -.04, .52, -.03, .06, .12), 0, 1)
    motif("peroxisomal PTS1", 3, {0: "SAC", 1: "KR", 2: "LM"},
          (-.20, -.55, -.35, -.45, -.55, -.35), 997, 998)

    # Peripheral golgins and trafficking machinery often contain coiled coils.
    # This broad feature has a small coefficient because many other proteins do.
    w = np.zeros((28, 20))
    for p in range(28):
        if p % 7 in (0, 3):
            w[p] = row({a: .8 for a in "LIVMA"}, default=-.3)
        else:
            w[p] = row({a: .4 for a in "EKQR"}, default=-.1)
        w[p, AA.index("P")] = -1.
    add("coiled coil", w / 5., -5. / 5.,
        (.10, .10, -.03, -.02, -.05, .20))

    # Internal domain evidence complements sorting signals on partial records.
    # These are conserved biochemical motifs, with modest localization weights
    # where a protein family itself occurs in several compartments.
    motif("type I PDZ-binding tail", 3, {0: "ST", 2: "ILVM"},
          (.08, -.03, .38, 0., -.03, .04), 997, 998)
    motif("serine threonine kinase catalytic loop", 7,
          {0: "H", 1: "R", 2: "D", 3: "LIV", 4: "K", 5: "P", 6: "QEN"},
          (.70, .12, .12, -.03, -.05, .02))
    motif("tyrosine kinase catalytic loop", 8,
          {0: "H", 1: "R", 2: "D", 3: "LIV", 4: "A", 5: "A", 6: "R", 7: "N"},
          (.55, .08, .30, -.03, -.05, .02))
    motif("small GTPase guanine-binding context", 8,
          {0: "ILV", 1: "ILV", 2: "ILV", 3: "G", 4: "N", 5: "K", 7: "D"},
          (.50, .05, .30, -.08, -.08, .30))
    motif("tubulin nucleotide-binding loop", 7,
          {0: "G", 1: "G", 2: "G", 3: "T", 4: "G", 5: "S", 6: "G"},
          (1.60, -.12, -.10, -.10, -.10, -.05))
    motif("homeodomain recognition helix", 6,
          {0: "W", 1: "F", 2: "Q", 3: "N", 4: "R", 5: "R"},
          (-.10, 2.0, -.10, -.10, -.10, -.05))
    motif("HSP70 nucleotide-binding context", 7,
          {0: "I", 1: "D", 2: "L", 3: "G", 4: "T", 5: "T", 6: "NY"},
          (.50, .15, -.03, .08, .08, .02))

    # Priors only set arbitrary threshold offsets; they cannot affect AUPRC.
    priors = np.array([.42, .36, .20, .10, .10, .06])
    result = dict(filters=filters, V=np.stack(columns, axis=1),
                  b=np.log(priors / (1. - priors)))
    return result, names


def build(features, classes):
    """Return weights using only constants and the supplied class names."""
    result, _ = _model()
    order = [COMPARTMENTS.index(str(c)) for c in classes]
    result["V"] = result["V"][order]
    result["b"] = result["b"][order]
    return result


if __name__ == "__main__":
    # Hand-constructed mechanism checks only: no fitting, labels, or real data.
    model, names = _model()

    def evaluate(sequence):
        x = np.zeros((1000, 20))
        first, last = sequence[:500], sequence[-500:]
        for p, a in enumerate(first):
            x[p, AA.index(a)] = 1.
        for p, a in enumerate(last, 1000 - len(last)):
            x[p, AA.index(a)] = 1.
        acts = []
        for f in model["filters"]:
            width = f["weight"].shape[0]
            response = np.full(f["end"] - f["start"], f["bias"], dtype=float)
            for j in range(width):
                response += x[f["start"] + j:f["end"] + j] @ f["weight"][j]
            response = np.maximum(response, 0.)
            acts.append(response.max() if f["pool"] == "max" else response.mean())
        z = np.array(acts)
        return model["V"] @ z + model["b"], dict(zip(names, z))

    assert 1 <= len(names) <= 64, len(names)
    background = "ADEFGHIKLMNPQSTVWYAEGDNQSTVP" * 8
    neutral, _ = evaluate(background)
    helix = "LIVLAVVIGVLLALVILVLLI"
    cases = {
        "soluble control": background,
        "basic NLS": background[:70] + "PKKKRKV" + background[77:],
        "internal membrane helix": background[:80] + helix + background[101:],
        "signal peptide": "MKR" + "LALVLLVAVALVLA" + "ASASA" + background,
        "ER retrieval": background[:-4] + "KDEL",
        "mitochondrial leader": "MLSRAVALRSSLATRLASSSASRA" + background,
        "prenylated tail": background[:-4] + "CVLM",
        "Rab tail": background[:-2] + "CC",
        "peroxisomal tail": background[:-3] + "SKL",
        "single residue": "M",
        "empty padding": "",
    }
    scored = {}
    for label, sequence in cases.items():
        scores, z = evaluate(sequence)
        assert np.all(np.isfinite(scores))
        scored[label] = scores
        print(label + ": " + " ".join(f"{v:+.3f}" for v in scores))
        if label == "ER retrieval":
            assert np.isclose(z["terminal KDEL family"], 1.)
        if label == "prenylated tail":
            assert np.isclose(z["terminal CaaX prenylation"], 1.)
        if label == "empty padding":
            assert all(value == 0. for value in z.values())

    assert scored["basic NLS"][1] > neutral[1]
    assert scored["internal membrane helix"][2] > neutral[2]
    assert scored["ER retrieval"][3] > neutral[3] + 3.
    assert scored["mitochondrial leader"][4] > neutral[4] + 1.
    assert scored["prenylated tail"][2] > neutral[2] + 1.
    assert scored["Rab tail"][5] > neutral[5] + .5
    assert scored["peroxisomal tail"][4] < neutral[4]

    # The membrane filters must not manufacture a span across position 499/500.
    seam = "D" * 490 + "L" * 10 + "D" * 100 + "L" * 10 + "D" * 490
    _, z = evaluate(seam)
    for name in names:
        if name.startswith("TM"):
            assert z[name] == 0., (name, z[name])

    a, b = build(None, COMPARTMENTS), build(None, COMPARTMENTS)
    assert np.array_equal(a["V"], b["V"])
    assert np.array_equal(a["b"], b["b"])
    for fa, fb in zip(a["filters"], b["filters"]):
        assert np.array_equal(fa["weight"], fb["weight"])
        assert (fa["bias"], fa["pool"], fa["start"], fa["end"]) == (
            fb["bias"], fb["pool"], fb["start"], fb["end"])
    print(f"Passed synthetic mechanism checks; {len(names)} filters.")
