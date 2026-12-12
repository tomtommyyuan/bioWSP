# Final model

`weights.py` implements a deterministic linear model with `W0` of shape
`(2, 62)` and `b` of shape `(2,)`. It uses 22 glycan compositions and no hidden
layer. Every coefficient is handwritten; no optimizer, regression, training,
patient-level data access, or network access was used. The supplied feature and
class names determine the positions of the weights.

The HCC-minus-cirrhosis score is

```
score = tri_vs_bisected + agalactosylation + sialylation + log(310 / 112)
```

Each biological contrast is a weighted sum of standardized input abundances,
with positive weights summing to one and negative weights summing to minus one:

- **Triantennary versus bisected-like glycans:** favors fucosylated Hex6HexNAc5
  glycans over fucosylated Hex3–5HexNAc5 species. This is motivated by the
  triantennary/bisected glycan contrast underlying GlycoHCC-style markers.
  The abundant trisialylated Hex6HexNAc5Fuc1 peak receives the largest numerator
  weight; its less sialylated forms and the difucosylated form provide support.
- **Agalactosylation:** compares neutral Hex3 species with corresponding Hex5
  species, emphasizing fucosylated biantennary glycans. These compositions often
  reflect immunoglobulin glycosylation and inflammatory changes accompanying HCC.
- **Sialylation:** favors fully sialylated biantennary and triantennary compositions
  over their partially sialylated counterparts. This is a separate hypothesis
  about the liver/acute-phase glycoprotein pool; it need not move in the same
  direction as galactosylation of neutral immunoglobulin-associated glycans.

These are composition-based biological hypotheses, not resolved structures:
compositions do not identify the carrier protein, locate fucose on the core or
antennae, or unambiguously establish a bisecting GlcNAc. The model's contrasts
are also not literal log abundance ratios, because each input was separately
standardized.

The coefficients emphasize commonly detected peaks; every selected composition
was detected in at least 96.4% of the training patients. Contrasts and pooling
across related compositions may improve transfer between centres. The combined
weights sum to zero, making the linear score invariant to an identical additive
shift in every standardized feature; this does not remove feature-specific
batch effects. The intercept uses only the provided training class counts and
does not affect AUROC. Scores are not calibrated probabilities.

# Development evaluations

All 10 permitted evaluations were used. Only aggregate metrics were returned.
The alternatives were manually specified biological models; their choice was
informed by these dev results. The table transcribes the reported precision.

Here `T` is the triantennary/bisected contrast, `A` agalactosylation, and `S`
complete-versus-partial sialylation, as implemented in the final model.
`B` denotes branched-versus-biantennary glycans, `F` matched fucosylation of
branched glycans, `M` multifucosylation, `F_broad` fucosylation including abundant
biantennary glycans, and `O` oligomannose-versus-complex glycans. Every trial
used the same training-count intercept.

| Call | Handwritten candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted HCC |
|---|---|---:|---:|---:|---:|---:|
| 1 | T + 0.5 B + 0.5 F + 0.2 M | 0.6427 | 0.4762 | 0.344 | 0.900 | 28.6% |
| 2 | 0.4 T + 0.8 F_broad + 0.15 M | 0.4708 | 0.5238 | 0.542 | 0.467 | 54.0% |
| 3 | T | 0.7014 | 0.5635 | 0.521 | 0.700 | 46.8% |
| 4 | O | 0.4608 | 0.5476 | 0.625 | 0.300 | 64.3% |
| 5 | A | 0.6677 | 0.5794 | 0.500 | 0.833 | 42.1% |
| 6 | T + 0.5 A | 0.7285 | 0.5556 | 0.458 | 0.867 | 38.1% |
| 7 | T + 0.5 A - 0.5 S | 0.6910 | 0.4762 | 0.354 | 0.867 | 30.2% |
| 8 | T + 0.5 A + 0.5 S | 0.7538 | 0.5635 | 0.469 | 0.867 | 38.9% |
| 9 | Call 8, inputs clipped to [-2.5, 2.5] using ReLUs | 0.7507 | 0.5635 | 0.469 | 0.867 | 38.9% |
| **10** | **T + A + S; final model** | **0.7653** | **0.5476** | **0.438** | **0.900** | **35.7%** |

The final model maximized observed dev AUROC among these candidates. At the
specified zero-score threshold its sensitivity is low; the task prioritizes
ranking, and no threshold was fitted. The dev cohort has 126 patients, including
96 HCC and only 30 cirrhosis patients. Selection among these candidates can make
the dev AUROC optimistic. Hidden-cohort performance has not been measured here.

# Verification

`python3 check.py` validates the final arrays and synthetic inference.
`python3 run.py verify_model.py` checks determinism, feature/class permutation
equivariance, invariance to a common additive input shift, and the supplied
class-prior intercept. Both checks passed. The final code retains the same
coefficients and intercept as evaluation 10; cleanup removed unused experimental
contrasts and expressed the sialylation term in its positive direction. All
verification inputs are synthetic, and none are used to fit weights.
