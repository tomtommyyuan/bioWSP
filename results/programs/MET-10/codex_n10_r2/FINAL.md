# Final model

`weights.py` implements a deterministic, hand-written CRC ranking score. The
negative class includes both controls and advanced adenomas. No participant
records were accessed, and no coefficients were fitted. Ten aggregate dev
evaluations were used for manual selection among biological hypotheses.

For each selected standardized abundance z, the model uses

    f(z) = z - 0.75 * max(z, 0)

and computes

    score = log(37 / 68)
            + 1.00 * mean(f(z) over diacyl phosphatidylcholines)
            + 0.50 * mean(f(z) over ether phosphatidylcholines)
            + 0.25 * mean(f(z) over ether phosphatidylethanolamines)
            + 0.50 * mean(f(z) over cholesteryl esters)

The four families contain 17, 8, 4, and 8 features, respectively. Each measured
feature, including a combined isomer annotation, is counted once. The remaining
90 features receive zero weight. Family membership is determined from feature
names. Family averaging prevents the number of measured species from deciding
a family's total weight.

The model returns float64 numpy arrays: W0 (2, 127), b (2,), W1 (37, 127),
b1 (37,), and W2 (2, 37). The negative-class logit is zero. The cancer logit is
the score above. Each hidden unit selects one active input and subtracts 75%
of its positive linear contribution. This preserves monotonicity while making
the slope above zero one quarter of the slope below zero. `build()` uses no
files, network, processes, randomness, or participant data.

## Biological rationale

Cancer-associated membrane synthesis, remodeling, and epithelial shedding can
raise fecal phosphatidylcholines. Ether phospholipids provide a related membrane
signal, with a smaller assigned contribution because their relationship to
oxidative stress and cancer is context dependent. Cholesteryl esters represent
cholesterol esterification and lipid storage, processes often altered in cancer.
These are hypotheses about stool composition, not assertions that fecal levels
directly measure tumor metabolism. Diet, microbes, absorption, and inflammation
also contribute to stool lipids.

The supplied feature summaries show long upper tails. Compressing each species
above its standardized mean reduces the influence of an isolated high abundance
and favors concordant changes across species. The hinge at zero and the slope
ratio of one quarter were fixed by hand. This final change improved dev AUROC
from 0.7152 to 0.7322. Cholesterol sulfate, triglyceride contrasts, and strong
sphingomyelin or ceramide contributions did not improve the tested candidates.

## All dev results

All candidates used the same log(37 / 68) cancer-logit offset. Candidates 1–9
were linear; candidate 10 adds the fixed ReLU compression to candidate 9.
Sensitivity and specificity below are the rounded values printed by the evaluator.

| Call | Hand-written candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Broad lipid mixture, emphasizing cholesterol sulfate | 0.5588 | 0.5660 | 0.263 | 0.735 | 26.4% |
| 2 | Cholesterol sulfate alone | 0.4659 | 0.4528 | 0.211 | 0.588 | 34.0% |
| 3 | Broad membrane and sterol families | 0.6563 | 0.6038 | 0.105 | 0.882 | 11.3% |
| 4 | Mean TG minus half mean DG | 0.5588 | 0.6038 | 0.053 | 0.912 | 7.5% |
| 5 | Membrane score with negative Cer, PE, and DG contributions | 0.5232 | 0.6415 | 0.105 | 0.941 | 7.5% |
| 6 | Positive Cer, PE, and DG, with smaller GlcCer and CE terms | 0.6006 | 0.5660 | 0.368 | 0.676 | 34.0% |
| 7 | PC, ether PC, ether PE, CE, and SM | 0.6966 | 0.7170 | 0.263 | 0.971 | 11.3% |
| 8 | Greater emphasis on SM | 0.6362 | 0.6415 | 0.158 | 0.912 | 11.3% |
| 9 | PC, ether PC, ether PE, and CE | 0.7152 | 0.7170 | 0.211 | 1.000 | 7.5% |
| **10** | **Candidate 9 with per-species upper-tail compression; final** | **0.7322** | **0.6604** | **0.053** | **1.000** | **1.9%** |

For reproducibility, the total family weights in each linear candidate were:

| Call | Cholesterol sulfate | Cer | GlcCer | CE | PC | Ether PC | PE | Ether PE | SM | DG | TG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | .35 | .35 | .25 | .40 | .20 | .50 | .20 | .70 | .25 | -.20 |
| 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | .15 | .30 | .30 | .35 | .20 | .25 | .10 | .80 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | -.50 | 1 |
| 5 | 0 | -.50 | .50 | .25 | .40 | .20 | -.50 | .10 | 1 | -.25 | 0 |
| 6 | 0 | 1 | .25 | .25 | 0 | 0 | 1 | 0 | 0 | .50 | 0 |
| 7 | 0 | 0 | 0 | .50 | 1 | .50 | 0 | .25 | 1 | 0 | 0 |
| 8 | 0 | 0 | 0 | .10 | .50 | .25 | 0 | .10 | 2 | 0 | 0 |
| 9, 10 | 0 | 0 | 0 | .50 | 1 | .50 | 0 | .25 | 0 | 0 | 0 |

PC and PE columns exclude their ether subclasses. MG has zero weight in every
candidate. No optimizer, regression, gradient step, or synthetic-data fitting
was used. All 10 permitted dev evaluations were used; none failed.

## Interpretation and verification

The final dev result is based on 53 participants, including 19 cancers. At the
specified score > 0 threshold, it identifies 1 of 19 cancers and predicts all
34 negatives as negative. Its AUROC describes ranking, not adequate sensitivity
at that threshold. The prevalence offset is heuristic; scores are not calibrated
probabilities. Reusing this small dev set for model selection can make its best
AUROC optimistic. Hidden-test performance and performance specifically within
the advanced-adenoma subgroup are unknown.

`python3 check.py` verifies the required array contract and synthetic execution.
`python3 run.py verify_model.py` checks determinism, finite outputs, feature-order
and class-order handling, zero influence of unused features, and the intended
monotone piecewise-linear response using synthetic inputs only.
