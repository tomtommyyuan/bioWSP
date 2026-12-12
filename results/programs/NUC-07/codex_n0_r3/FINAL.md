`weights.py` implements a deterministic, hand-written model with 37 convolutional
filters of widths 1–32. It uses only NumPy. Every coefficient and motif is specified
in the source; there is no training, fitting, external model, or data access.

The main biological prior is that H3K4me3 frequently marks active promoters, many
of which overlap GC-rich, CpG-rich islands. The model combines:

- Whole-window GC and CpG frequencies, with a smaller additional contribution
  from the central 500 bases. Most evidence remains independent of peak position.
- Mean and maximum GC enrichment in 32-base windows, which can detect a short
  GC-rich segment within a longer window.
- CpGs gated by their surrounding GC content, plus closely spaced CpG pairs.
  These features reward CpG clustering and GC-rich context beyond isolated CpGs.
- Small bonuses for SP1, ETS/GABP, NRF1, E2F, YY1, USF/MYC, CRE, NF-Y, and
  TATA-like recognition sequences. These are hand-written consensuses, not fitted
  position-weight matrices. Selected longer motifs tolerate one mismatch.
- Modest penalties for CpA/TpG frequency and two characteristic Alu segments.
  CpA/TpG provide a weak prior related to historical CpG depletion; Alu detection
  addresses a source of GC-rich sequence outside active Pol-II promoters.

Motif filters use equal coefficients for both orientations, with palindromes
included once. Composition filters and pooling intervals are also symmetric.
Consequently the score is invariant to reverse complementation, as appropriate
for reference-strand windows near genes on either strand.

The score is the weighted sum of pooled activations minus 3.5. The intercept is
a hand-set operating point, not a calibrated probability threshold, and does not
affect AUROC. Sequence composition carries most of the evidence; individual
motif bonuses and repeat penalties are deliberately modest.

Validation commands:

- `python3 check.py`
- `python3 run.py synthetic_checks.py`

Both pass. The synthetic checks cover dimensions, deterministic construction,
finite scores, strand invariance, CpG-context gating, and increased scores for
CpG-rich controls, including a localized segment. No parameters were fit or
tuned using these controls, and they provide no estimate of hidden-test AUROC.

The model predicts sequence propensity rather than measuring chromatin. Inactive
CpG islands, unusual GC-rich repeats, and extreme G-rich sequences can score
highly. Active promoters lacking CpG islands may be missed. K562-specific
transcription, methylation, and chromatin accessibility are not observable from
these inputs. Hidden-test accuracy and AUROC remain unknown.
