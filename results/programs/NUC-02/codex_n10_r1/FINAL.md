# Final handwritten splice-acceptor detector

The final model is `weights.py`, implementing `build(features, classes)` with
51 filters, widths 2–32, and two output logits. It uses only NumPy and fixed,
handwritten constants. Building the model is deterministic and performs no
file access, network access, or process execution. No training, regression,
gradient updates, or synthetic-data fitting was performed.

## Biological design

- Exact central AG recognition supplies strong acceptor evidence. A conjunction
  filter prevents double-counting this prior when both strand motifs occur.
- A handwritten position-weight matrix represents the upstream polypyrimidine
  tract, the immediate YAG consensus, and the first exonic bases. Frequencies
  are approximate biological assumptions, not estimates from sequence data.
- Most context filters require the terminal AG. A much weaker ungated version
  supplies tract evidence for rare noncanonical acceptors.
- A short consensus filter and an intron-to-exon composition-change filter
  complement the longer tract model.
- Negative conjunction filters recognize competing AGs 4–22 bases upstream,
  reflecting the relatively AG-poor interval downstream of a branch point.
- Weak, pooled branch-point consensus evidence is sought 18–45 bases upstream.
  Its contribution is small because human branch-point sequences are diverse.
- Every directional feature has its reverse-complement counterpart. The final
  central placements are forward AG at zero-based positions 298–299 and reverse
  CT at 301–302. Development comparisons support these strand-specific endpoint
  conventions. They allow more precise placement than a broad central scan.

These features combine obligatory splice-site sequence with surrounding intron
context, helping distinguish true boundaries from incidental genomic AGs. The
final comparison removed two redundant tract features per strand and improved
AUROC. Scores are ranking scores, not calibrated probabilities.

## Development results

All 10 permitted evaluations were used, each on 4,000 windows. Only reported
aggregate metrics were available; no development or test sequences were read.
The final model, from evaluation 10, achieved:

| Metric | Result |
| --- | --- |
| AUROC | **0.9907** |
| Accuracy | **0.9627** |
| Sensitivity | 0.972 |
| Specificity | 0.954 |
| Predicted positive | 51.0% |

The evaluated `weights.py` SHA-256 prefix is `9273ac7d5f5b`.
The full history, including unsuccessful coordinate hypotheses and every
reported metric, is in [DEV_RESULTS.md](DEV_RESULTS.md). The selected model has
the highest reported development AUROC. Hidden-test performance was not measured.

## Validation

`python3 check.py` validates the model structure and sandbox execution.
`python3 run.py probe.py` checks filter bounds and finite weights, compares
synthetic intact/disrupted acceptors, verifies strand symmetry with the
annotation-coordinate adjustment, and checks an all-unknown input. These checks
do not fit or update any parameters.

Both commands passed on the final model. The checker confirmed 51 filters and
the same SHA-256 prefix as evaluation 10. All synthetic strand comparisons
matched; intact-acceptor scores exceeded disrupted and purine-rich controls,
and the all-unknown input received a negative score.
