# Hand-written serum N-glycome model

The final submission is `weights.py`, containing deterministic NumPy
`build(features, classes)`. It returns a linear model with `W0` of shape
`(2, 62)` and `b` of shape `(2,)`, without a hidden layer. Thirty-one glycan
compositions have nonzero score coefficients. Feature and class positions
are resolved by name.

The HCC score is `1 + w @ x`. The HCC and cirrhosis logits are respectively
half this score and minus half this score. The intercept of 1 is a rounded
log odds from the supplied training class counts, not a fitted threshold.
Every coefficient was specified by hand; there was no optimization,
regression, training, or access to patient-level data. Development results
were used to select among the hand-written hypotheses below.

## Biological rationale

The model combines three related signals:

- **Branching:** triantennary and highly sialylated tetraantennary
  compositions receive positive weights relative to less-branched complex
  glycans. This reflects altered glycan processing and liver-derived serum
  glycoprotein composition in HCC. The triantennary versus putatively
  bisected biantennary contrast is inspired by established serum glycan
  markers distinguishing HCC from cirrhosis.
- **Terminal sialylation:** fully sialylated complex compositions receive
  additional positive weight relative to less-sialylated counterparts.
  This is a separate aspect of altered liver and acute-phase glycoprotein
  processing, and improved the development ranking.
- **Neutral glycan galactosylation:** a smaller contrast favors
  agalactosylated and monogalactosylated over fully galactosylated neutral
  complex glycans, representing a possible inflammatory immunoglobulin
  contribution.

The contrasts include both fucosylated and non-fucosylated compositions.
A small additional positive coefficient is assigned to the doubly
fucosylated, trisialylated triantennary composition. A fucosylation-focused
model and a high-mannose model performed poorly on development data and
were not retained as separate score components.

Most selected compositions are detected in essentially all training
patients. Coefficients pool related compositions to reduce dependence on
one peak. Except for the small doubly fucosylated contribution, the weights
sum to zero within each fucosylation state, limiting sensitivity to a
common additive shift across the included standardized features. These
choices are intended to support transfer across centres, but do not prove
that the model will transfer.

These are contrasts of standardized abundances, not literal glycan
concentration ratios. Composition alone cannot establish branching
isomers, bisecting GlcNAc, fucose linkage, sialic-acid linkage, or carrier
protein identity. The structural interpretations are therefore proxies.

## Development evaluations

All 10 permitted evaluations were used, each on 126 patients (96 HCC).
Sensitivity and specificity are reproduced at the evaluator's reported
precision. All variants used the same score intercept of 1.

| Call | Hand-written model | AUROC | Accuracy | Sensitivity | Specificity | Predicted HCC |
|---|---|---:|---:|---:|---:|---:|
| 1 | Fucosylated triantennary/bisected contrast with branching support, linear | 0.6983 | 0.5000 | 0.406 | 0.800 | 35.7% |
| 2 | Matched fucosylated/non-fucosylated contrasts, linear | 0.3979 | 0.5238 | 0.562 | 0.400 | 57.1% |
| 3 | Broad branching across both fucosylation states, linear | 0.7163 | 0.5317 | 0.417 | 0.900 | 34.1% |
| 4 | High-mannose versus sialylated biantennary contrast, linear | 0.5146 | 0.6270 | 0.688 | 0.433 | 65.9% |
| 5 | Model 3 with inputs clipped to [-2.5, 2.5] through fixed ReLU units | 0.7160 | 0.5794 | 0.500 | 0.833 | 42.1% |
| 6 | Triantennary/bisected contrast only, clipped | 0.6795 | 0.5952 | 0.562 | 0.700 | 50.0% |
| 7 | Tetraantennary versus less-branched complex glycans, clipped | 0.6663 | 0.2540 | 0.021 | 1.000 | 1.6% |
| 8 | Broad branching plus terminal sialylation, clipped | 0.7535 | 0.5476 | 0.438 | 0.900 | 35.7% |
| 9 | Model 8 plus neutral glycan galactosylation contrast, clipped | 0.7615 | 0.4365 | 0.281 | 0.933 | 23.0% |
| **10** | **Model 9 without clipping; final linear model** | **0.7681** | **0.3571** | **0.167** | **0.967** | **13.5%** |

The final model had the highest observed development AUROC. Its reported
`weights.py` SHA-256 prefix was `cd25fe0699b6`. The development AUROC was
used for model selection and is not an independent estimate of test
performance. The separate test cohort has not been evaluated.

The zero threshold predicts few HCC patients and has low sensitivity;
the score should be interpreted as a ranking, not a calibrated disease
probability. No development-based intercept adjustment was made because
the objective is AUROC and the weights must remain hand-specified.

## Verification

`python3 check.py` was used to validate the model interface, array shapes,
finite values, and execution on synthetic inputs. No synthetic inputs
were used to fit any coefficients.
