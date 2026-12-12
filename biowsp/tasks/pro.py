"""PRO: protein sequence properties, read by convolutional models over the 20 amino acids.

A secretory signal peptide from a mammalian protein's first 70 residues (PRO-01); intrinsic disorder residue by
residue (PRO-02); the compartments of the cell in which a human protein is recorded, from its two ends (PRO-05,
multilabel); and helix, strand or coil at every residue of a chain (PRO-06).
"""
from __future__ import annotations

import numpy as np

from .. import metrics as M
from ..families import PROTEIN, Conv, ResidueConv


class _Residues:
    """Inputs {"codes", "known"} of whole sequences; the targets are the labels of the known residues, row-major."""

    def load(self, split: str):
        with self.npz(split) as z:
            return {"codes": z["codes"], "known": z["known"]}, z["label"][z["known"]].astype(np.int64)


class SignalPeptide(Conv):
    """PRO-01: the first 70 residues of a mammalian protein -> does it begin with a secretory signal peptide."""

    id, slug, title, domain = "PRO-01", "signalp_sp1", "Sec/SPI signal-peptide detection", "PRO"
    classes, primary, unit = ["no_signal_peptide", "signal_peptide"], "auroc", "homology cluster"
    alphabet, length = PROTEIN, 70

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   AUPRC {m['auprc']:.4f}   sensitivity {m['sensitivity']:.4f}   "
                f"specificity {m['specificity']:.4f}   ({m['n']:,} proteins, {m['positive_rate']:.3f} scored "
                f"above zero)")


class Disorder(_Residues, ResidueConv):
    """PRO-02: a mammalian protein's sequence -> which residues are intrinsically disordered (known residues only)."""

    id, slug, title, domain = "PRO-02", "disorder_experimental", "Intrinsic disorder (CAID2)", "PRO"
    classes, primary, unit = ["ordered", "disordered"], "auprc", "homology cluster"
    alphabet, length = PROTEIN, 4096

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   sensitivity {m['sensitivity']:.4f}   "
                f"specificity {m['specificity']:.4f}   ({m['n']:,} residues with a known label)")


class Compartment(Conv):
    """PRO-05: a human protein's first and last 500 residues -> which of six compartments it is recorded in."""

    id, slug, title, domain = "PRO-05", "human_compartment", "Protein subcellular localization", "PRO"
    classes = ["Cytoplasm", "Nucleus", "Cell membrane", "Endoplasmic reticulum", "Mitochondrion", "Golgi apparatus"]
    primary, head, unit = "macro_auprc", "multilabel", "homology cluster"
    alphabet, length = PROTEIN, 1000

    def report(self, m: dict) -> str:
        per = "  ".join(f"{c} {v:.3f}" for c, v in m["auprc"].items())
        return (f"macro AUPRC {m['macro_auprc']:.4f}   macro AUROC {m['macro_auroc']:.4f}   ({m['n']:,} proteins)"
                f"\n  AUPRC per compartment: {per}")


class SecondaryStructure(_Residues, ResidueConv):
    """PRO-06: a protein chain's sequence -> helix, strand or coil at every scored residue (one score per class)."""

    id, slug, title, domain = "PRO-06", "secondary_structure_q3", "Three-state secondary structure (CB513)", "PRO"
    classes, primary, unit = ["helix", "strand", "coil"], "accuracy", "homology cluster"
    alphabet, length = PROTEIN, 1024

    def metrics(self, out, y) -> dict:
        m = M.multiclass_metrics(np.asarray(out), np.asarray(y), len(self.classes))
        m["accuracy"] = M.metric("accuracy", out, y)          # Q3: the share of scored residues whose class is right
        return m

    def check_summary(self, out) -> str:
        pred = np.bincount(np.argmax(out, axis=1), minlength=len(self.classes))
        return "predicted classes of the residues of the synthetic inputs: " + ", ".join(
            f"{c} {n}" for c, n in zip(self.classes, pred))

    def report(self, m: dict) -> str:
        lines = [f"Q3 {m['accuracy']:.4f}   macro-F1 {m['macro_f1']:.4f}   ({m['n']:,} scored residues)", "",
                 f"{'class':<10}{'recall':>8}{'precision':>11}{'F1':>8}"]
        for c, r, p, f in zip(self.classes, m["recall"], m["precision"], m["f1"]):
            lines.append(f"{c:<10}{r:>8.3f}{p:>11.3f}{f:>8.3f}")
        lines += ["", "confusion matrix (rows: true class, columns: predicted class; class indices as in classes.txt)",
                  " " * 12 + "".join(f"{j:>8}" for j in range(len(self.classes)))]
        for i, row in enumerate(m["confusion"]):
            lines.append(f"{i} {self.classes[i]:<9}" + "".join(f"{v:>8}" for v in row))
        return "\n".join(lines)


TASKS = [SignalPeptide(), Disorder(), Compartment(), SecondaryStructure()]
