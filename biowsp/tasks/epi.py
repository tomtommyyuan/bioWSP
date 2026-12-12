"""EPI: DNA methylation. Chronological age and current smoking from one panel of 63 CpG sites of whole blood (Illumina
450K beta values, the same panel for both), and the lineage of sorted human cells from the methylation of gene
promoters (whole-genome bisulfite sequencing). Dense models."""
from __future__ import annotations

import numpy as np

from ..families import Dense, Table


class BloodAge(Dense):
    """EPI-01: 63 CpG beta values of whole blood -> recorded age in years."""

    id, slug, title = "EPI-01", "blood_chronological_age", "Blood methylation age"
    domain, primary, unit, head = "EPI", "mae", "person", "scalar"
    classes = ["age_years"]
    synthetic = Table.synthetic

    def report(self, m: dict) -> str:
        return (f"MAE {m['mae']:.3f} years   RMSE {m['rmse']:.3f}   R^2 {m['r2']:.4f}   Spearman {m['spearman']:.4f}   "
                f"Pearson {m['pearson']:.4f}   ({m['n']:,} persons)")


class BloodSmoking(Dense):
    """EPI-02: the same 63 CpG beta values -> current smoker or never smoker (scored on another cohort)."""

    id, slug, title = "EPI-02", "blood_current_smoking", "Smoking from blood methylation"
    domain, primary, unit = "EPI", "auroc", "person"
    classes = ["never_smoker", "current_smoker"]
    synthetic = Table.synthetic

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted smoker {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} persons)")


class CellLineage(Dense):
    """EPI-03: promoter methylation of 212 genes -> one of eight lineages of a sample of sorted cells."""

    id, slug, title = "EPI-03", "methylation_tissue_origin", "Methylation cell-lineage typing"
    domain, primary, unit = "EPI", "macro_f1", "donor proxy"
    classes = ["epithelial", "endothelial", "lymphoid", "myeloid", "mesenchymal", "neural", "endocrine",
               "striated_muscle"]

    def synthetic(self) -> np.ndarray:
        return np.random.default_rng(1).uniform(0.0, 1.0, size=(100, len(self.features())))

    def report(self, m: dict) -> str:
        rec = "  ".join(f"{c} {r:.2f}" for c, r in zip(self.classes, m["recall"]))
        return f"macro F1 {m['macro_f1']:.4f}   accuracy {m['accuracy']:.4f}   ({m['n']} samples)\n  recall: {rec}"


TASKS = [BloodAge(), BloodSmoking(), CellLineage()]
