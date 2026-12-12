"""CYT: mass cytometry (CyTOF). Which manually gated bone-marrow population a cell belongs to, from its surface
markers (32 or 13 of them), and whether a blood cell comes from a sample stimulated by B-cell receptor / Fc receptor
cross-linking, from 14 phospho-protein levels. Input: x = asinh(v / 5) of every marker's signal v.
"""
from __future__ import annotations

import numpy as np

from ..families import Dense


class Cytometry(Dense):
    """Marker levels of one cell -> a class."""

    domain, primary, unit = "CYT", "macro_f1", "cell"
    background: tuple[float, float]     # synthetic inputs: range of a marker's background level,
    positive: tuple[float, float]       # range of a positive level,
    share: float                        # and the share of markers at a positive level

    def load(self, split: str):
        with self.npz(split) as z:
            return z["X"].astype(np.float64), z["y"]

    def synthetic(self) -> np.ndarray:
        """101 random cells: row 0 all zeros; in every other row each marker at a background level, a random share
        of them at a positive level."""
        rng, F = np.random.default_rng(1), len(self.features())
        X = np.zeros((101, F))
        body = rng.uniform(*self.background, size=(100, F))
        on = rng.random((100, F)) < self.share
        body[on] = rng.uniform(*self.positive, size=int(on.sum()))
        X[1:] = body
        return X

    def report(self, m: dict) -> str:
        w = max(len(c) for c in self.classes) + 2
        cw = max(6, len(f"{max(max(r) for r in m['confusion'])}") + 1)
        lines = [f"macro-F1 {m['macro_f1']:.4f}   accuracy {m['accuracy']:.4f}   ({m['n']:,} cells)", "",
                 f"{'class':<{w}}{'recall':>8}{'precision':>11}{'F1':>8}"]
        for c, r, p, f in zip(self.classes, m["recall"], m["precision"], m["f1"]):
            lines.append(f"{c:<{w}}{r:>8.3f}{p:>11.3f}{f:>8.3f}")
        lines += ["", "confusion matrix (rows: true class, columns: predicted class; class indices as in classes.txt)",
                  " " * (w + 3) + "".join(f"{j:>{cw}}" for j in range(len(self.classes)))]
        for i, row in enumerate(m["confusion"]):
            lines.append(f"{i:<3}{self.classes[i]:<{w}}" + "".join(f"{v:>{cw}}" for v in row))
        return "\n".join(lines)


class Levine32(Cytometry):
    id, slug, title = "CYT-01", "levine32", "Bone-marrow typing (32 markers)"
    classes = ["CD34+CD38lo_HSCs", "CD34+CD38+CD123-_HSPCs", "CD34+CD38+CD123+_HSPCs", "Pro_B_cells", "Pre_B_cells",
               "Mature_B_cells", "Plasma_B_cells", "CD4_T_cells", "CD8_T_cells", "CD16-_NK_cells", "CD16+_NK_cells",
               "pDCs", "Monocytes", "Basophils"]
    background, positive, share = (-0.3, 1.0), (2.0, 6.5), 0.25


class Levine13(Cytometry):
    id, slug, title = "CYT-02", "levine13", "Bone-marrow typing (13 markers)"
    classes = ["HSC", "MPP", "CMP", "GMP", "MEP", "Pre-B_I", "Pre-B_II", "Immature_B", "Mature_CD38mid_B",
               "Mature_CD38lo_B", "Plasma_cell", "Naive_CD4+_T", "Mature_CD4+_T", "Naive_CD8+_T", "Mature_CD8+_T", "NK",
               "Plasmacytoid_DC", "Myelocyte", "CD11b-_Monocyte", "CD11bmid_Monocyte", "CD11bhi_Monocyte",
               "Erythroblast", "Megakaryocyte"]
    background, positive, share = (-1.0, 1.0), (2.0, 6.5), 0.3


class BcrXL(Cytometry):
    """Every cell carries the condition of its sample (reference or stimulated); test samples are other donors'."""

    id, slug, title = "CYT-03", "bcrxl", "BCR/FcR stimulation detection"
    classes, primary, unit = ["Reference", "BCR-XL"], "auroc", "sample"
    background, positive, share = (-0.5, 1.5), (1.5, 5.0), 0.3

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   accuracy {m['accuracy']:.4f}   sensitivity {m['sensitivity']:.3f}   "
                f"specificity {m['specificity']:.3f}   predicted positive {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} cells)")


TASKS = [Levine32(), Levine13(), BcrXL()]
