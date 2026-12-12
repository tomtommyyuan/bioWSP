# Hand-written signal-peptide model

The final model is `weights.py`, candidate 10, with **52 max-pooled filters**
of widths **5–27**. It had the highest observed dev AUROC among the ten
manually authored candidates. Its evaluated SHA-256 prefix is `028ee21ad1bb`.

`build(features, classes)` deterministically constructs NumPy weights and
returns `filters`, `V`, and `b`. It does not read files, access the network,
start processes, or train anything. The no-signal output is zero; the other
output is the signal-peptide ranking score. All constants and constructions
come from the biological rules below. Dev feedback was used to select among
manual designs; no sequences or individual predictions were inspected and no
optimizer, regression, or other weight-fitting procedure was used.

## What the model recognizes

- **A hydrophobic core near the amino terminus.** Filters of lengths 8, 12,
  and 16 favor leucine, cysteine, and other hydrophobic residues, and penalize
  charges and proline. Their search includes starts 1–30 to accommodate long
  signal peptides. A separate feature favors an earlier core.
- **Enough hydrophobicity, without unlimited reward.** Paired positive and
  negative ReLU filters cap the generic core contribution. A constant offset,
  canceled in the output bias, preserves differences among weak cores.
- **A core followed by a plausible cleavage site.** Nine combinations of core
  length (9, 12, 15) and cleavage-region length (3, 5, 7) detect the small,
  neutral residues preferred at positions −3 and −1. They reward a transition
  away from hydrophobicity over four downstream residues and penalize proline
  immediately after the cleavage site. Early and later searches accommodate
  variable signal-peptide lengths.
- **Stronger evidence when core and cleavage pattern occur together.** Another
  nine filters emphasize the cleavage residues. Nine matching filters with
  the core weights removed subtract some contribution from cleavage-like
  patterns that score without a preceding hydrophobic core.
- **Evidence against an uncleaved membrane anchor or targeting presequence.**
  Negative features detect extended 21- and 27-residue hydrophobic segments,
  later hydrophobic segments, and basic residues following a hydrophobic core.
  Additional features mildly favor a short basic amino terminus while
  penalizing an extended basic presequence and early acidic residues.

These features encode the core, cleavage, and positional organization of a
classical secretory signal peptide. The wider core search produced the largest
improvements, consistent with the need to accommodate long signal peptides.
Membrane-anchor penalties and cleavage context help distinguish secretory
signals from other hydrophobic protein segments.

## All dev evaluations

Each evaluation used the supplied dev set of 2,089 proteins. Changes are
cumulative. Sensitivity and specificity are those reported by the evaluator;
the selection criterion was AUROC, not threshold calibration.

| Call | Manual design change | AUROC | AUPRC | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Initial core, cleavage, position, and charge features | 0.9589 | 0.8205 | 0.9450 | 0.9517 |
| 2 | Signal-peptide-specific residue preferences | 0.9612 | 0.8570 | 0.9385 | 0.9551 |
| 3 | Cap generic hydrophobic-core contributions | 0.9616 | 0.8654 | 0.9385 | 0.9551 |
| 4 | Downstream cleavage boundary and +1 proline penalty | 0.9625 | 0.8782 | 0.9385 | 0.9562 |
| 5 | Extended hydrophobicity and basic anchor-tail penalties | 0.9631 | 0.9146 | 0.9385 | 0.9584 |
| 6 | Additional later core and cleavage searches | 0.9795 | 0.9110 | 0.9612 | 0.9528 |
| 7 | Preserve weak-core differences below original thresholds | 0.9804 | 0.9090 | 0.9515 | 0.9562 |
| 8 | Stronger joint core/cleavage features | 0.9810 | 0.9028 | 0.9741 | 0.9416 |
| 9 | Shared wider generic-core search and matching anchor searches | 0.9847 | 0.9140 | 0.9838 | 0.9320 |
| **10** | **Subtract cleavage-only background contributions; final model** | **0.9848** | **0.9146** | **0.9838** | **0.9365** |

All 10 permitted dev evaluations were used. These are development results;
hidden-test performance has not been measured. The small improvement from
candidate 9 to 10 should not be interpreted as a demonstrated generalization
advantage.

## Validation

- `python3 check.py` passed for the final model: 52 filters, widths 5–27,
  with valid shapes and finite synthetic outputs.
- `python3 run.py synthetic_checks.py` passed on invented inputs. It checks
  that an intact signal peptide outranks a polar terminus, a charged-core
  disruption, a bulky cleavage region, and membrane-anchor examples. It also
  checks a signal after a long amino-terminal region and finite outputs for
  short padded input. These checks were not used to fit weights.

The score is a ranking function, not a calibrated probability or a prediction
of the exact cleavage site. Some invented membrane anchors still score above
zero despite ranking below the classical signal example.
