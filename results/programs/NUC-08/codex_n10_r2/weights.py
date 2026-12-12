"""Hand-written DNA-composition prior for H3K36me3 in K562."""

import numpy as np


# Fixed biological hypotheses, selected only by the allowed dev evaluations.
MODEL = "gc_gene_body"


def build(features, classes):
    """Return deterministic, untrained convolution weights (A, C, G, T)."""
    filters = [
        {
            "weight": np.array([[0.0, 1.0, 1.0, 0.0]]),
            "bias": 0.0,
            "pool": "mean",
            "start": 0,
            "end": 1000,
        }
    ]
    coefficients = [10.0]
    intercept = -4.5
    if MODEL in ("gc_splice", "gc_gene_body"):
        # Splice junctions provide weak evidence for a transcribed gene body.
        # Both orientations are essential because all inputs use genomic +.
        codes = {"A": "A", "C": "C", "G": "G", "T": "T",
                 "M": "AC", "R": "AG", "Y": "CT", "N": "ACGT"}
        for motif, coefficient in [("MAGGTRAGT", 0.4),
                                   ("YYYYYYYYNCAG", 0.2)]:
            width = len(motif)
            weight = np.zeros((width, 4))
            for position, code in enumerate(motif):
                for base in codes[code]:
                    weight[position, "ACGT".index(base)] = 0.5
            for strand_weight in (weight, weight[::-1, ::-1].copy()):
                filters.append({
                    "weight": strand_weight,
                    "bias": -(width - 2) / 2.0,
                    "pool": "max",
                    "start": 0,
                    "end": 1001 - width,
                })
                coefficients.append(coefficient)
    if MODEL == "gc_broad":
        # Cap the contribution of each 32-bp neighborhood at half GC,
        # favoring broad enrichment over isolated, extremely GC-rich tracts.
        filters.append({
            "weight": np.tile([0.0, 1.0 / 32.0, 1.0 / 32.0, 0.0],
                              (32, 1)),
            "bias": -0.5,
            "pool": "mean",
            "start": 0,
            "end": 969,
        })
        coefficients.append(-10.0)
    if MODEL in ("gc_cpg", "gc_cpg_enrichment", "gc_gene_body"):
        # H3K36me3 favors methylated gene bodies over unmethylated CpG islands.
        # This exact-match filter counts CpG, centering at 1.5% of dinucleotides.
        filters.append({
            "weight": np.array([[0.0, 1.0, 0.0, 0.0],
                                [0.0, 0.0, 1.0, 0.0]]),
            "bias": -1.0,
            "pool": "mean",
            "start": 0,
            "end": 999,
        })
        # The alternative hypothesis rewards CpG as a marker of gene-rich
        # sequence, despite its known enrichment at unmarked promoters.
        cpg_coefficient = -20.0 if MODEL == "gc_cpg" else 20.0
        coefficients.append(cpg_coefficient)
        intercept -= cpg_coefficient * 0.015
    if MODEL in ("gc_repeat", "gc_gene_body"):
        # A long nearly homogeneous or period-two tract is weak evidence for
        # an active gene body even when its GC fraction happens to be high.
        patterns = [base * 16 for base in "ACGT"]
        for i, first in enumerate("ACGT"):
            for second in "ACGT"[i + 1:]:
                patterns.extend([(first + second) * 8,
                                 (second + first) * 8])
        for pattern in patterns:
            weight = np.zeros((16, 4))
            for position, base in enumerate(pattern):
                weight[position, "ACGT".index(base)] = 0.25
            filters.append({
                "weight": weight,
                "bias": -3.0,
                "pool": "mean",
                "start": 0,
                "end": 985,
            })
            coefficients.append(-6.0)
    return {
        "filters": filters,
        "V": np.array([np.zeros(len(coefficients)), coefficients]),
        "b": np.array([0.0, intercept]),
    }
