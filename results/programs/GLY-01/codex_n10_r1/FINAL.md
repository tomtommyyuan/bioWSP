# Final model

`weights.py` implements a deterministic, hand-written linear model with
`W0` of shape `(2, 62)` and `b` of shape `(2,)`. It uses eight compositions;
all other weights are zero. There is no hidden layer, training, optimizer,
regression, patient-data access, network access, or subprocess use in `build()`.

With the supplied feature order, the HCC-minus-cirrhosis score is

```text
log(310 / 112)
  + 0.45 * (x[43] - x[58])
  + 0.30 * (x[33] - x[54])
  + 0.10 * (x[31] - x[39])
  + 0.15 * (x[18] - x[42])
```

Each pair compares two versus one sialic acid, holding Hex(5), HexNAc count,
and fucose count constant:

| Backbone | Disialylated index | Monosialylated index | Score coefficient |
|---|---:|---:|---:|
| Hex(5)HexNAc(4) | 43 | 58 | 0.45 |
| Hex(5)HexNAc(4)dHex(1) | 33 | 54 | 0.30 |
| Hex(5)HexNAc(5) | 31 | 39 | 0.10 |
| Hex(5)HexNAc(5)dHex(1) | 18 | 42 | 0.15 |

The code looks up compositions and classes by name. Class logits are
symmetrical: the HCC row gets half of the score and the cirrhosis row its
negative. The intercept is the log odds from the supplied training counts.
It affects threshold-based predictions but not AUROC.

## Biological rationale and limits

Altered terminal sialylation is a plausible serum signature of HCC-associated
changes in hepatic glycoprotein production and glycan processing. The score
expresses the hypothesis that more complete sialylation helps distinguish HCC
from cirrhosis. Within-backbone comparisons reduce dependence on changes in
the abundance of an entire glycan family. Because inputs were separately
standardized, these are standardized abundance contrasts, not exact molar
ratios or biochemical sialylation fractions.

Ordinary biantennary backbones receive 75% of the contribution. Compositions
compatible with bisected biantennary glycans receive the remaining 25%, with
their more abundant fucosylated pair weighted more heavily. The numerical
weights were manually specified as simple biological hypotheses, and the
final candidate was selected using the allowed aggregate dev results.
All eight selected peaks were detected in 100% of training patients. Their
reliable detection and the small number of contrasts give a reason to expect
better transfer than reliance on rare peaks, although transfer to the unseen
centre remains unverified.

Compositions do not resolve linkage, core versus antennary fucose, or glycan
isomers. In particular, HexNAc(5) does not prove a bisected structure. Serum
patterns also reflect inflammation and liver function, not just tumor biology.
This is an experimental ranking score, not a calibrated HCC probability.

## All observed dev results

Ten of ten permitted evaluations were used. Each evaluation used 126 patients:
96 HCC and 30 cirrhosis. Sensitivity and specificity below retain the precision
printed by the evaluator. No patient-level values or labels were inspected.

| Call | Hand-written candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted HCC |
|---|---|---:|---:|---:|---:|---:|
| 1 | Branching, fucosylation, bisected-glycan and galactosylation contrasts | 0.5573 | 0.4206 | 0.333 | 0.700 | 32.5% |
| 2 | Triantennary versus putatively bisected glycans | 0.6924 | 0.6270 | 0.594 | 0.733 | 51.6% |
| 3 | Candidate 2 plus tri- and tetra-antennary branching | 0.7111 | 0.3254 | 0.125 | 0.967 | 10.3% |
| 4 | Candidate 3 plus sialylation | 0.7479 | 0.3889 | 0.208 | 0.967 | 16.7% |
| 5 | Bi- and triantennary sialylation alone | 0.7698 | 0.8016 | 0.979 | 0.233 | 92.9% |
| 6 | Candidate 5 plus a smaller triantennary/bisected contrast | 0.7622 | 0.7460 | 0.781 | 0.633 | 68.3% |
| 7 | Ordinary biantennary sialylation, four glycans | 0.7993 | 0.7857 | 0.948 | 0.267 | 89.7% |
| **8** | **75% ordinary plus 25% putatively bisected biantennary sialylation; final** | **0.8101** | **0.7778** | **0.938** | **0.267** | **88.9%** |
| 9 | Equal contributions from all four biantennary pairs | 0.7809 | 0.7619 | 0.865 | 0.433 | 79.4% |
| 10 | Candidate 8, each pair contrast clipped to [-2.5, 2.5] using eight ReLU units | 0.8076 | 0.7778 | 0.938 | 0.267 | 88.9% |

The final model reproduces candidate 8, which had the highest observed dev
AUROC. The dev set informed candidate selection, so this result is not an
independent estimate of hidden-test performance. At the stipulated zero
threshold its specificity is low; the intercept was not tuned on dev labels.
No hidden-test evaluation was available.

## Reproducibility and validation

`candidate_definitions.py` preserves the exact hand-written contrasts and
combinations for candidates 1--9. Its optional `candidate` argument selects
an archived version; the final `weights.py` does not import this archive.
Candidate 10 used candidate 8's coefficients and replaced each pair difference
`t` by `t - relu(t - 2.5) + relu(-t - 2.5)`.

Both final validation commands passed:

- `python3 check.py`: `CHECK OK`, final weights SHA-256 prefix
  `5a8fdcc7e4ab`, `W0 (2, 62)` with 16 nonzero entries.
- `python3 run.py verify_model.py`: exact array equality with archived
  candidate 8, deterministic construction, the score formula, and invariance
  to feature/class reordering all passed on synthetic inputs only.

No weights were estimated from those inputs.
