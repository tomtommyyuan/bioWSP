"""VAR: human variant effects. Whether an observed human single-nucleotide variant destroys the splicing of its exon,
from the natural and the variant 170-nt minigene construct, scored by one shared convolutional scorer."""
from __future__ import annotations

from ..families import DNA, PairedConv


class Mfass(PairedConv):
    """VAR-01: a natural and a variant splicing construct -> strong loss of exon inclusion (MFASS assay)."""

    id, slug, title = "VAR-01", "mfass", "Splice disruption (MFASS)"
    domain, primary, unit = "VAR", "auprc", "exon background"
    classes = ["spliced", "strong_loss"]
    alphabet, length = DNA, 170
    sign = -1.0             # f is splicing strength; the strong-loss score is f(natural) - f(variant)

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   sensitivity {m['sensitivity']:.4f}   "
                f"specificity {m['specificity']:.4f}   ({m['n']:,} variants, {m['positive_rate']:.3f} scored "
                f"above zero)")


TASKS = [Mfass()]
