# Final model

`weights.py` implements a deterministic, hand-written mortality ranking model
with a linear branch and 11 ReLU units. `build(features, classes)` uses names to
place its NumPy weights and returns `W0`, `b`, `W1`, `b1`, and `W2`. It neither
reads files nor accesses a network or starts processes. There was no training,
regression, optimizer, or fitting to synthetic observations. All coefficients
and thresholds were manually specified from prognostic reasoning; the permitted
aggregate dev evaluations were used to choose among these manual alternatives.

The final model is evaluation 10, with dev **AUROC 0.8006** on 407 people
(95 deaths). Its evaluated weights.py SHA-256 prefix is `872f4b3922c8`.

## Rationale

- Age increases risk, with steeper increases at older ages to reflect all-cause
  mortality. A small young-age term moderates the favorable effect of youth.
  Age thresholds are heuristics in the supplied standardized coordinates;
  their approximate age interpretations are not recovered raw-data statistics.
- Tumour size and positive-node count increase risk with diminishing marginal
  effects. The node curve emphasizes the first few involved nodes. Higher
  histologic grade also increases risk.
- ER/PR positivity and ESR1, PGR, BCL2, SCUBE2, and BAG1 expression contribute
  favorable evidence. HER2 status, ERBB2, and GRB7 contribute adverse evidence.
  Modest overlapping weights limit repeated counting of receptor biology.
- An average of five proliferation transcripts contributes adverse evidence.
  At high proliferation, its slope decreases; an additional ER-dependent term
  strengthens its contribution in ER-positive tumours. This reflects the
  usefulness of proliferation for distinguishing lower-risk from higher-risk
  luminal disease. Both ER groups retain increasing risk with proliferation.
- MMP11 and a small CD68 term add adverse evidence; GSTM1 adds a small favorable
  contribution. Missingness indicators make modest adjustments rather than
  treating median-filled measurements as known normal findings. Their signs
  are heuristic assumptions, not estimated associations.

These terms combine anatomical disease burden, tumour biology, and age-related
mortality. They are motivated by general breast-cancer prognosis and expression
panel biology, not an implementation of a validated clinical assay. The score
is for ranking: the arbitrary constant intercept does not calibrate five-year
death probabilities.

## All dev evaluations

Each change below is relative to evaluation 1 unless explicitly stated otherwise.
Scaling a clinical contribution includes its linear and ReLU coefficients.

| Call | Manually specified variant | AUROC | Accuracy | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Initial clinical and gene-panel model | 0.7942 | 0.7936 | 0.274 | 0.952 |
| 2 | All expression contributions multiplied by 0.5 | 0.7888 | 0.7838 | 0.168 | 0.971 |
| 3 | All expression contributions multiplied by 1.5 | 0.7942 | 0.7740 | 0.295 | 0.920 |
| 4 | Positive-node contribution multiplied by 1.5 | 0.7917 | 0.7961 | 0.326 | 0.939 |
| 5 | Age contribution multiplied by 1.5 | 0.7887 | 0.7715 | 0.253 | 0.929 |
| 6 | Age contribution multiplied by 0.5 | 0.7914 | 0.7764 | 0.211 | 0.949 |
| 7 | Tumour-size contribution multiplied by 1.5 | 0.7942 | 0.7887 | 0.284 | 0.942 |
| 8 | Each proliferation weight raised from 0.075 to 0.12 | 0.7881 | 0.7813 | 0.274 | 0.936 |
| 9 | Non-proliferation expression contributions multiplied by 1.5 | 0.7989 | 0.7789 | 0.274 | 0.933 |
| 10 | Call 9 plus proliferation saturation and an ER-dependent proliferation term; final | **0.8006** | **0.7813** | **0.274** | **0.936** |

All 10 permitted dev evaluations were used. AUROC determined selection; the
other metrics use the evaluator's classification rule and were not optimized.
The dev set was reused for model selection, so the best dev AUROC can be
optimistic. No individual observations, labels, or hidden-test results were
inspected.

## Validation

- `python3 check.py` verifies the final weights' shapes and values and exercises
  the model on synthetic inputs.
- `python3 run.py verify_model.py` checks determinism, finite outputs, increasing
  risk with age, size, nodes, grade, and proliferation over synthetic grids,
  and invariance to reordering the feature and class names. No parameters are
  adjusted by these checks.
