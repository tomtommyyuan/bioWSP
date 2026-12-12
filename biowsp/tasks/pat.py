"""PAT: pathology morphometry. Named measurements of an object that the source outlined, never pixels: benign or
malignant from the nuclear measurements of a breast fine-needle aspirate (WDBC), and which of four cell types a
hand-outlined nucleus of an H&E tile is (MoNuSAC), from its shape, staining and surroundings. Inputs are not
standardised.
"""
from __future__ import annotations

from ..families import Dense, Table


class Morphometry(Dense):
    """Measurements of one object -> a class."""

    domain = "PAT"
    synthetic = Table.synthetic         # uniform between each feature's 1st and 99th training percentile (meta.json)


class WdbcDiagnosis(Morphometry):
    """Two records of one case stay in the same split."""

    id, slug, title = "PAT-01", "wdbc_diagnosis", "Breast-lesion malignancy (WDBC)"
    classes, primary, unit = ["benign", "malignant"], "auroc", "case"

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted malignant {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} records)")


class MonusacNucleusType(Morphometry):
    """The test set is the source's own test patients."""

    id, slug, title = "PAT-03", "monusac_nucleus_type", "Nucleus typing (MoNuSAC)"
    classes, primary, unit = ["epithelial", "lymphocyte", "neutrophil", "macrophage"], "macro_f1", "patient"

    def report(self, m: dict) -> str:
        rec = "  ".join(f"{c} {r:.2f}" for c, r in zip(self.classes, m["recall"]))
        return f"macro F1 {m['macro_f1']:.4f}   accuracy {m['accuracy']:.4f}   ({m['n']:,} nuclei)\n  recall: {rec}"


TASKS = [WdbcDiagnosis(), MonusacNucleusType()]
