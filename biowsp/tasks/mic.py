"""MIC: the human microbiome. Colorectal cancer versus control from a stool metagenome, and the body site of a
metagenome, both from species-level MetaPhlAn3 profiles (curatedMetagenomicData).

Input: x = log10(a + 1e-5) for each of the 2,075 species, a being its relative abundance as a fraction (an undetected
species has x = -5), followed by the sample's Shannon diversity and its number of detected species.
"""
from __future__ import annotations

import numpy as np

from ..families import Dense
from .cel import class_report

PSEUDO = 1e-5          # x = log10(fraction + PSEUDO)
EXTRA = 2              # the last two inputs: shannon_diversity, observed_species


class Metagenome(Dense):
    """A sample's species profile -> a class."""

    domain = "MIC"

    def load(self, split: str):
        with self.npz(split) as z:
            return z["X"].astype(np.float64), z["y"]

    def synthetic(self) -> np.ndarray:
        """101 random profiles: row 0 detects nothing; every other row 20-200 random species with Dirichlet fractions."""
        rng = np.random.default_rng(1)
        S = len(self.features()) - EXTRA
        X = np.full((101, S + 2), np.log10(PSEUDO))
        X[0, S:] = 0.0
        for i in range(1, 101):
            k = int(rng.integers(20, 201))
            a = rng.dirichlet(np.full(k, 0.3))
            j = rng.choice(S, k, replace=False)
            X[i, j] = np.log10(a + PSEUDO)
            pos = a[a > 0]
            X[i, S], X[i, S + 1] = -(pos * np.log(pos)).sum(), float((a > 0).sum())
        return X

    def report(self, m: dict) -> str:
        if len(self.classes) == 2:
            return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                    f"specificity {m['specificity']:.3f}   predicted positive {100 * m['positive_rate']:.1f}%   "
                    f"({m['n']:,} samples)")
        return class_report(self.classes, m, "samples")


class GutCrc(Metagenome):
    """Stool samples of case-control studies of colorectal cancer; the test set is one whole study."""

    id, slug, title = "MIC-01", "gut_crc", "Colorectal cancer (gut microbiome)"
    classes, primary, unit = ["control", "CRC"], "auroc", "study"


class BodySite(Metagenome):
    """All samples of one person are in the same split."""

    id, slug, title = "MIC-03", "body_site", "Microbiome body-site classification"
    classes, primary, unit = ["stool", "oralcavity", "skin", "vagina", "nasalcavity"], "macro_f1", "subject"


TASKS = [GutCrc(), BodySite()]
