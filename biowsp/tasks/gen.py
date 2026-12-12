"""GEN: human genetics and recombination. Haploinsufficiency of a gene from its expression across adult tissues, the
density of detected meiotic crossovers in 10-Mb windows from reference-sequence measurements, and whether a
European GWAS lead replicates in South Asians or a European tag SNP still tags in African haplotypes. Dense models."""
from __future__ import annotations

import numpy as np

from .. import metrics as M
from ..families import Dense, Table


def _with_counts(m: dict, out, y) -> dict:
    """The binary metrics plus the AUPRC of the score and the class counts."""
    out, y = np.asarray(out), np.asarray(y)
    return m | {"auprc": M.metric("auprc", out[:, 1] - out[:, 0], y),
                "positives": int((y == 1).sum()), "negatives": int((y == 0).sum())}


class Haploinsufficiency(Dense):
    """GEN-01: median expression in 54 adult tissues (GTEx) -> ClinGen haploinsufficient or dosage-insensitive."""

    id, slug, title = "GEN-01", "gene_haploinsufficiency", "Gene haploinsufficiency"
    domain, primary, unit = "GEN", "auroc", "paralog family"
    classes = ["dosage_sensitivity_unlikely", "haploinsufficient"]
    fixed_order = True
    synthetic = Table.synthetic

    def metrics(self, out, y) -> dict:
        return _with_counts(super().metrics(out, y), out, y)

    def report(self, m: dict) -> str:
        return (f"AUROC {m['auroc']:.4f}   AUPRC {m['auprc']:.4f}   accuracy {m['accuracy']:.4f}   "
                f"sensitivity {m['sensitivity']:.3f}   specificity {m['specificity']:.3f}   "
                f"predicted haploinsufficient {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} genes, {m['positives']:,} HI / {m['negatives']:,} not)")


class CrossoverDensity(Dense):
    """GEN-02: eight sequence measurements of a 10-Mb hg38 window -> detected crossover events per sperm per Mb."""

    id, slug, title = "GEN-02", "meiotic_recombination_rate", "Detected meiotic crossover-event density"
    domain, primary, unit, head = "GEN", "spearman", "chromosome", "scalar"
    classes = ["detected_event_density"]
    fixed_order = True

    def synthetic(self) -> np.ndarray:
        # each standardized input uniform between its smallest and largest training value
        m, rng = self.meta, np.random.default_rng(1)
        cols = []
        for f in m["features"]:
            s = m["feature_train_stats"][f]
            lo, _, hi = s["train_min_median_max"]
            cols.append(rng.uniform((lo - s["train_mean"]) / s["train_sd"], (hi - s["train_mean"]) / s["train_sd"],
                                    size=100))
        return np.stack(cols, axis=1)

    def report(self, m: dict) -> str:
        return (f"Spearman {m['spearman']:.4f}   Pearson {m['pearson']:.4f}   R^2 {m['r2']:.4f}   "
                f"MAE {m['mae']:.5f} events/sperm/reference-Mb   ({m['n']:,} windows)")


class GwasReplication(Table):
    """GEN-04: a European-discovery GWAS lead and the South Asian cohort's design -> concordant replication."""

    id, slug, title = "GEN-04", "cross_ancestry_gwas_replication", "Cross-ancestry GWAS replication"
    domain, primary, unit = "GEN", "auprc", "locus"
    classes = ["not_replicated", "replicated"]

    def metrics(self, out, y) -> dict:
        return _with_counts(super().metrics(out, y), out, y)

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   "
                f"predicted replicated {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} leads, {m['positives']} replicated / {m['negatives']:,} not)")


class TagSnpTransfer(Table):
    """GEN-05: a European tag-index SNP pair in LD (r^2 >= 0.8) -> still r^2 >= 0.8 in African haplotypes."""

    id, slug, title = "GEN-05", "gwas_tag_snp_transferability", "Cross-ancestry tag-SNP transfer"
    domain, primary, unit = "GEN", "auprc", "locus"
    classes = ["ld_not_retained", "ld_retained"]

    def metrics(self, out, y) -> dict:
        return _with_counts(super().metrics(out, y), out, y)

    def report(self, m: dict) -> str:
        return (f"AUPRC {m['auprc']:.4f}   AUROC {m['auroc']:.4f}   "
                f"predicted retained {100 * m['positive_rate']:.1f}%   "
                f"({m['n']:,} pairs, {m['positives']:,} retained / {m['negatives']:,} not)")


TASKS = [Haploinsufficiency(), CrossoverDensity(), GwasReplication(), TagSnpTransfer()]
