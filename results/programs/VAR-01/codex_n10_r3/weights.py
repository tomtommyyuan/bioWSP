"""Hand-written splice-site recognition; no learned parameters or data access."""

import numpy as np


def build(features, classes):
    filters = []
    coefficients = []

    def add(weight, bias, start, end, coefficient, pool="max"):
        filters.append({
            "weight": np.asarray(weight, dtype=float),
            "bias": float(bias), "pool": pool,
            "start": int(start), "end": int(end),
        })
        coefficients.append(float(coefficient))

    # Approximate human major-spliceosome donor frequencies, in A,C,G,T order.
    # Positions are exon -3,-2,-1 and intron +1 through +6 (MAG|GTRAGT).
    donor_p = np.array([
        [.35, .35, .20, .10],
        [.60, .12, .15, .13],
        [.09, .035, .84, .035],
        [.001, .001, .997, .001],
        [.001, .012, .001, .986],
        [.58, .025, .37, .025],
        [.72, .08, .12, .08],
        [.08, .055, .81, .055],
        [.12, .16, .12, .60],
    ])
    donor = np.log2(4.0 * donor_p)
    add(donor, 0.0, 97, 139, 2.0)
    # U1 recruitment has diminishing returns: once a donor already has strong
    # consensus support, extra agreement need not improve exon inclusion.
    add(donor, -6.0, 97, 139, -1.0)
    add(donor, -10.0, 97, 139, -1.0)

    # Acceptor window: -26 through the first exonic base. The AG must be
    # supported by a polypyrimidine tract and a pyrimidine at position -3.
    acceptor = np.zeros((27, 4))
    for j in range(2, 22):
        pyrimidine_p = .65 if j < 11 else .80
        acceptor[j] = .25 * np.log2(4 * np.array([
            (1-pyrimidine_p)/2, pyrimidine_p/2,
            (1-pyrimidine_p)/2, pyrimidine_p/2,
        ]))
    acceptor[22] = .5 * np.log2(4 * np.array([.10, .40, .10, .40]))
    acceptor[23] = np.log2(4 * np.array([.04, .65, .03, .28]))
    acceptor[24] = np.log2(4 * np.array([.997, .001, .001, .001]))
    acceptor[25] = np.log2(4 * np.array([.001, .001, .997, .001]))
    acceptor[26] = .5 * np.log2(4 * np.array([.25, .15, .50, .10]))
    add(acceptor, 0.0, 15, 56, 1.0)

    # SR-protein enhancer and hnRNP silencer recognition. The magnitudes are
    # deliberately smaller than an essential splice-site base's contribution.
    motifs = [
        ("GAAGAA", .25), ("GAAGAG", .25),
        ("GAGGAA", .25), ("GAGGAG", .25),
        ("GGAGGA", .25), ("AGAAGA", .25),
        ("AAGAAG", .25), ("CAGAAG", .25),
        ("SRSASGA", .40), ("SSNG", .15),
        ("ACDGS", .30), ("GAAGA", .20),
        ("TAGG", -.50), ("TAGGG", -.25),
        ("GGGG", -.25), ("TCTT", -.20),
        ("CTCTCT", -.30), ("CACACA", -.15),
    ]
    iupac = {"A": "A", "C": "C", "G": "G", "T": "T",
             "S": "CG", "R": "AG", "Y": "CT", "D": "AGT",
             "N": "ACGT"}
    for motif, coefficient in motifs:
        width = len(motif)
        weight = np.array([[float(base in iupac[code]) for base in "ACGT"]
                           for code in motif])
        # A soft positional prior: central bases certainly belong to the exon;
        # either outer shoulder may instead be intronic, depending on length.
        for left, right, fraction in [(41, 141, .35),
                                      (61, 121, .35),
                                      (81, 100, .30)]:
            end = right - width + 1
            add(weight, 1-width, left, end,
                coefficient * fraction * (end-left), pool="mean")

    return {"filters": filters,
            "V": np.array([coefficients], dtype=float),
            "b": np.zeros(1, dtype=float)}
