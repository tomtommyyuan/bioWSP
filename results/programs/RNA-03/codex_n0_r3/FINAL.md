# Hand-written RBFOX2 binding model

`weights.py` supplies a deterministic, NumPy-only `build(features, classes)`
with 22 convolutional filters. All weights are fixed by hand; no data,
training, fitting, network access, or external files are used.

The main signal is an exact **GCAUG** site, with a substantial bonus for
**UGCAUG**, the canonical RBFOX recognition sequence. **UGCAUGU** gets a
small additional bonus. Max pooling detects whether a motif occurs, while
rescaled mean pooling rewards additional sites. Every possible motif
position is scanned, including the window edges. Small overlapping bonuses
within 36 and 20 bases of the window center encode a broad positional prior
without requiring that the binding site sit at the peak center.

Two low-weight motif matrices give weak responses to single substitutions,
mostly at the internal A and U. They require the two core guanines and
reject two core substitutions. These are qualitative affinity heuristics,
not measured binding energies. Two additional filters give a small bonus
for uridines in the six bases flanking each side of an exact GCAUG site;
this term cannot activate without that exact core. It is a sequence
preference, not a prediction of RNA accessibility.

The bound score adds these signals to a log prior odds of `log(1/4)`.
The other class score is zero. The intercept does not affect ranking,
and the resulting scores are not calibrated probabilities.

This model should transfer across cell lines and held-out genes because
it primarily encodes the protein's direct RNA recognition specificity.
It cannot capture binding mediated by protein partners, distant RNA
structure, or cellular context, and some unbound windows will also contain
canonical motifs. The smaller variant, flank, and position terms are
uncertain biological priors. Without real data or scoring feedback,
predictive AUPRC and AUROC cannot be established.

Validation completed successfully:

- `python3 check.py`: the supplied sandbox accepted all 22 filters, with
  widths 5–17, and evaluated random synthetic inputs successfully.
- `python3 run.py synthetic_checks.py`: constructed sequences confirmed
  motif-strength ordering, the repeated-site bonus, detection at every
  legal hexamer position including both edges, motif-dependent flank
  gating, and deterministic builds. These checks were used only to verify
  behavior; no parameters were fitted or changed using their results.
