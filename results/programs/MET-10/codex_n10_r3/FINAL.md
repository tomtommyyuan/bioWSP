# Hand-written faecal lipid model

The final model is in `weights.py`. It is evaluation **8**, with file SHA-256
prefix **ac8c990e085e**. Its dev AUROC was **0.7709**. Evaluation 7 tied this
AUROC; evaluation 8 was retained because it reduces the influence of unusually
high individual cholesterol ester values before combining them.

`build(features, classes)` deterministically returns NumPy arrays for the
specified architecture, with 12 ReLU units. It uses only feature and class
names and fixed constants. It does not read files, access a network, start
processes, or fit parameters. Advanced adenomas remain in `ctrl_or_aa`.

## Exact score

Define `q(z) = z - 0.75 * max(z - 1, 0)`. This is linear up to 1, then retains
one quarter of the slope. The threshold is in the supplied standardized input
units; family averages are not standardized again.

The cancer-minus-negative logit is:

```text
score = -0.6
        + 2.0 * weighted_mean(q(each cholesterol ester))
        + 0.3 * q(mean(diacyl phosphatidylcholines))
        + 0.3 * q(mean(sphingomyelins))
        - 0.3 * q(mean(diacylglycerols))
        - 0.8 * q(mean(triacylglycerols))
```

Cholesterol ester averaging weights, normalized by their sum of 9, are:

| Species | Relative weight |
|---|---:|
| CE(18:1) | 2.0 |
| CE(18:2) | 2.0 |
| CE(20:2) | 1.0 |
| CE(20:4) | 1.5 |
| CE(20:5) | 0.5 |
| CE(22:4) | 1.0 |
| CE(22:5) | 0.5 |
| CE(22:6) | 0.5 |

The other contributing families use equal weights within each family. The
diacyl PC group excludes ether PCs and plasmalogens. Ceramides, glucosylceramides,
cholesterol sulfate, PEs, ether phospholipids, and MG have zero coefficients.
There are 98 contributing input species. Symmetric output rows give logits
`[-score/2, score/2]` in the supplied class order. Names determine indices, so
reordering features or classes preserves the meaning of the score.

## Biological rationale

The principal hypothesis is that altered cholesterol esterification and lipid
storage in cancer, together with release of cellular material into the bowel,
can increase faecal cholesterol esters. Oleate and linoleate receive larger
priors as common cholesterol-storage acyl chains. Arachidonate gets an
intermediate prior because of its connection to inflammatory lipid turnover.
The remaining esters provide supporting evidence with less influence.

PCs and sphingomyelins supply a smaller membrane-lipid contribution that could
reflect epithelial shedding. The negative glyceride terms express a relative
sterol/membrane-versus-glyceride hypothesis: neutral faecal lipids also reflect
diet, digestion, and microbial processing. This is a difference between
standardized family scores, not a measured biochemical concentration ratio.

Family averaging prevents the 51 TG species from dominating simply through
their number. The piecewise-linear transformation limits the influence of the
long positive tails described in TASK.md while preserving increasing scores
for increasing cholesterol esters. These are biological hypotheses, not
mechanisms established by this dataset.

The intercept was fixed at -0.6 throughout the comparisons, approximately the
log odds associated with the stated 37:68 training class balance. It has no
effect on AUROC. The score is not a calibrated probability.

## All dev evaluations

All 10 permitted calls were used. Each scored the full 53-person dev set,
including 19 cancers and 34 negatives. Coefficients were specified manually;
no participant-level values, predictions, or labels were inspected. The dev
metrics were used to compare and select these hand-written hypotheses.

| Call | Model hypothesis/change | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Broad positive, family-balanced lipid score | 0.6053 | 0.6792 | 0.368 | 0.853 | 22.6% |
| 2 | Cholesterol ester emphasis, modest negative glycerides | 0.6796 | 0.6981 | 0.263 | 0.941 | 13.2% |
| 3 | Cholesterol sulfate emphasis | 0.4985 | 0.4717 | 0.316 | 0.559 | 39.6% |
| 4 | Sphingolipid emphasis | 0.6223 | 0.6038 | 0.211 | 0.824 | 18.9% |
| 5 | CE 2.0, PC 0.3, SM 0.3; other families zero | 0.7446 | 0.6792 | 0.263 | 0.912 | 15.1% |
| 6 | Call 5 plus DG -0.3 and TG -0.8 | 0.7539 | 0.7170 | 0.263 | 0.971 | 11.3% |
| 7 | Call 6 with the CE species priors listed above | **0.7709** | **0.8113** | **0.526** | **0.971** | **20.8%** |
| 8 | Call 7 with each CE softened before averaging; **selected** | **0.7709** | **0.8113** | **0.526** | **0.971** | **20.8%** |
| 9 | Call 8 with DG +0.5, testing a lipolysis hypothesis | 0.7368 | 0.7358 | 0.316 | 0.971 | 13.2% |
| 10 | Call 8 with stronger CE(18:1)/CE(18:2) emphasis | 0.7585 | 0.8113 | 0.526 | 0.971 | 20.8% |

Calls 1–7 softened each family mean. Calls 8–10 softened individual CEs and
retained family-level softening for the other terms. Call 10's relative CE
weights were 3 for each of CE(18:1) and CE(18:2), 1.5 for CE(20:4), and 0.5
for each other CE; they were normalized by their sum of 10.

At the specified `score > 0` threshold, the selected model has 10 true
positives, 33 true negatives, 1 false positive, and 9 false negatives on dev.
The threshold therefore has limited sensitivity despite useful ranking.
Selection among 10 candidates on a small dev set can make the selected dev
AUROC optimistic. Hidden-test performance is unknown, and these results do
not establish clinical diagnostic validity.

## Validation

- `python3 check.py` passed for the final evaluated file: W0 `(2, 127)`,
  W1 `(12, 127)`, W2 `(2, 12)`, and valid biases.
- `python3 run.py validate_model.py` passed: independent score-expression
  equivalence on constructed inputs, finite arrays, determinism, invariance
  to feature/class reordering, and the intended CE tail slope.
- No optimization, regression, gradient steps, or synthetic-data fitting
  were performed. No extra dev evaluation was used after restoring call 8.
