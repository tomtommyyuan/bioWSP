"""RNA: RNA binding. Whether RBFOX2 binds a 101-nt RNA window in eCLIP, from the sequence alone, by a one-layer
convolutional model; written for K562 and scored on gene loci of HepG2 that are absent from the K562 windows."""
from __future__ import annotations

from ..families import RNA, Conv


class RbpEclip(Conv):
    """RNA-03: a 101-nt RNA window -> a reproducible RBFOX2 eCLIP peak, against unenriched matched windows."""

    id, slug, title = "RNA-03", "rbp_eclip", "RBFOX2 binding (eCLIP)"
    domain, primary, unit = "RNA", "auprc", "gene locus"
    classes = ["not_enriched", "bound"]
    alphabet, length = RNA, 101

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   sensitivity {m['sensitivity']:.4f}   "
                f"specificity {m['specificity']:.4f}   ({m['n']:,} windows, {m['positive_rate']:.3f} scored "
                f"above zero)")


TASKS = [RbpEclip()]
