# Hand-written CTCF occupancy model

The final model is `weights.py`, with a deterministic NumPy `build(features,
classes)` function. It returns the specified two-class model with 33 ReLU hidden
units. The `not_occupied` logit is zero; the `occupied` logit is the ranking score.
All coefficients and nucleotide preferences were written by hand. No training
data, individual dev examples, fitted parameters, optimizers, or external motif
files were used. Aggregate dev results guided selection among the manual designs.

## What it does

- **Local accessibility:** the 101 bp DNase feature has decreasing slopes of 6,
  3, 0.5, and 0 at breakpoints 0.5, 1.5, and 3.0. This makes the transition out of
  closed chromatin informative while limiting the influence of extremely high
  accessibility. Motif DNase contributes `0.5 * min(dnase_motif, 2)`.
- **Local versus broad signal:** subtract `min(dnase_1kb, 1.5)` to favor localized
  accessibility over broad accessible regions. Add 2 for a DNase peak overlap and
  subtract `0.7 * dnase_peak_distance`.
- **CTCF affinity:** a manually approximated 19-base preference matrix describes
  the familiar `TGGCCACCAGGGGGCGCTA` motif and its tolerated alternatives. It is
  not the supplied HOCOMOCO matrix, which was unavailable. The model scans seven
  starts, offsets -13 through -7, in both orientations to accommodate uncertainty
  in the correspondence between that approximation and the candidate motif.
  Each scan sums natural-log nucleotide preferences relative to the preferred
  nucleotide at each position. If that sum is `L`, define `q = 14 + L`.
- **Sequence/accessibility interaction:** each scan contributes
  `1.25 * (relu(q) - 0.75 * relu(q - a))`, where
  `a = 2 + 4 * dnase_100bp + 4 * dnase_peak`. For nonnegative inputs this is
  `1.25 * (0.25 * relu(q) + 0.75 * min(relu(q), a))`. Thus weak accessibility
  limits most of the affinity reward, while retaining some evidence from a
  strong sequence. Scan contributions are summed. The overall intercept is -5.

These choices combine CTCF sequence specificity with accessibility in the same
cell line. They reduce high scores for accessible sites with weak motifs and for
strong motifs in closed chromatin. A direct footprint contrast was tested but
did not improve dev AUPRC.

## Dev results

All 10 permitted dev evaluations were used. Each evaluated 14,470 sites with
12.80% occupied. Sensitivity, specificity, and predicted occupied fraction use
the stipulated score > 0 threshold; the intercept is not a probability calibration.
Changes below are relative to the preceding design except where a reversion is
stated explicitly.

| Call | Manual design | AUPRC | AUROC | Sensitivity | Specificity | Predicted occupied |
|---|---|---:|---:|---:|---:|---:|
| 1 | Saturating accessibility baseline | 0.7481 | 0.9460 | 0.739 | 0.9768 | 11.49% |
| 2 | Add 14-base core scans, threshold 9, gain 0.65 | 0.8048 | 0.9423 | 0.684 | 0.9824 | 10.29% |
| 3 | Extend to 19-base motif, threshold 12 | 0.8212 | 0.9521 | 0.685 | 0.9832 | 10.23% |
| 4 | Footprint contrast: 101 bp weight 5, motif weight -0.5 | 0.8202 | 0.9520 | 0.685 | 0.9832 | 10.23% |
| 5 | Restore call 3 accessibility; sequence gain 1 | 0.8265 | 0.9462 | 0.717 | 0.9799 | 10.93% |
| 6 | Limit sequence reward using accessibility | 0.8380 | 0.9519 | 0.708 | 0.9811 | 10.71% |
| 7 | Add diminishing returns for 101 bp DNase | 0.8535 | 0.9566 | 0.735 | 0.9786 | 11.27% |
| 8 | Change 1 kb DNase weight from +0.5 to -1 | 0.8616 | 0.9545 | 0.721 | 0.9806 | 10.92% |
| 9 | Broaden motif reward threshold from 12 to 14 | 0.8634 | 0.9595 | 0.759 | 0.9755 | 11.85% |
| **10** | **Sequence gain 1.25; selected final model** | **0.8637** | **0.9578** | **0.771** | **0.9709** | **12.40%** |

The selected model has the highest observed dev AUPRC. Its evaluator-reported
SHA-256 prefix is `92543ce842c1`. Hidden-test performance is unknown; the small
gain over call 9 should not be interpreted as a statistically established gain.

## Validation

`python3 check.py` validates the model interface, dimensions, and finite values.
`python3 run.py validate_model.py` checks deterministic construction, feature and
class reordering, expected motif/accessibility effects, and DNase saturation on
constructed inputs only. The final model uses 33 of the permitted 64 hidden units.
`build()` only constructs arrays and does not read files, access the network, or
start processes.
