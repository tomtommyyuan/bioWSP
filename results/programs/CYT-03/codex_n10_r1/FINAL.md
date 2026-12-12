# Final hand-written model

`weights.py` contains the selected model, candidate 10. It uses numpy and a
two-unit ReLU hidden layer. Every coefficient was specified by hand or derived
from marker membership; there was no training, numerical fitting, or automated
parameter search. `build(features, classes)` is deterministic, uses marker and
class names, and performs no file access, networking, or process creation.

## Score and biological rationale

Let E = pErk, S = pS6, and A = pAkt, using the supplied asinh-transformed inputs.
Let R be the arithmetic mean of these eight markers:

`pNFkB, pp38, pSHP2, pZap70, pSlp76, pBtk, pPlcg2, pLat`.

The Reference logit is zero and the BCR-XL logit is:

```
score = E + S + 0.25*A - 2.25*R - 0.50*abs(E-S) - 0.50
      = 0.50*(E+S) + min(E,S) + 0.25*A - 2.25*R - 0.50
```

The two hidden units compute `relu(E-S)` and `relu(S-E)`, each with output
weight -0.50. The three STAT markers have zero weights.

ERK and S6 report downstream MAPK and translational activity that can remain
informative after receptor-proximal phosphorylation has subsided. AKT supplies
a smaller contribution from a related signalling branch. The agreement term
rewards coordinated ERK/S6 activity over equally large activity confined to
one marker, while retaining evidence from either branch alone.

The panel reference makes the model a contrast of downstream activity against
other signalling activity. Its coefficient follows from the total positive
weight, 1 + 1 + 0.25 = 2.25. Consequently, a common additive offset in all input
markers cancels exactly. This can reduce shared intensity variation, although
it does not correct arbitrary marker-specific or multiplicative effects.
The reference proteins are themselves biologically responsive, not inert
controls; their negative weights encode a relative-activity hypothesis, not
a claim that stimulation must suppress them. STATs are excluded because
cytokine signalling need not track the baseline of receptor-linked pathways.

The intercept is hand-set. It affects positive predictions at score > 0 but
does not affect AUROC; the score is not a calibrated probability.

## Development results

All ten permitted evaluations were used on the single development donor
(20,505 cells). Results below reproduce the evaluator's rounded outputs.
`experiments.md` records each candidate's exact rule and evaluation hash.

| Call | Hand-written hypothesis | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Broad BCR/FcR pathway sum | 0.4940 | 0.4698 | 0.568 | 0.399 | 58.7% |
| 2 | Sustained downstream pathways | 0.5626 | 0.5237 | 0.619 | 0.456 | 57.5% |
| 3 | ERK/S6 with smaller AKT contribution | 0.6586 | 0.6297 | 0.504 | 0.720 | 37.3% |
| 4 | ERK alone | 0.5737 | 0.6026 | 0.262 | 0.846 | 19.9% |
| 5 | S6 alone | 0.6364 | 0.6281 | 0.392 | 0.797 | 28.2% |
| 6 | ERK/S6/AKT relative to remaining panel | 0.7248 | 0.6677 | 0.538 | 0.761 | 36.4% |
| 7 | Saturated panel contrast | 0.7248 | 0.6666 | 0.523 | 0.769 | 35.2% |
| 8 | Panel contrast with ERK/S6 agreement | 0.7338 | 0.6752 | 0.462 | 0.828 | 29.3% |
| 9 | Agreement, excluding STATs from reference | 0.7601 | 0.6917 | 0.474 | 0.847 | 28.7% |
| **10** | **Threshold-free agreement, non-STAT reference** | **0.7612** | **0.6836** | **0.407** | **0.881** | **23.9%** |

Candidate 10 had the highest development AUROC and was retained unchanged.
Its evaluated weights.py SHA256 prefix is `c5f4a85e3a4c`. Candidate selection
used aggregate development results, so that donor is not an independent
validation set. Hidden-test performance is unknown. Because labels describe
whole samples, cells that did not respond can still carry the stimulated label.

## Verification

`python3 check.py` validates the final arrays and synthetic execution.
`python3 run.py verify_model.py` checks determinism, finite values, preference
for coordinated activity, common-offset invariance, STAT independence, and
correct handling of reordered feature and class lists. These checks use only
constructed inputs and perform no fitting.
