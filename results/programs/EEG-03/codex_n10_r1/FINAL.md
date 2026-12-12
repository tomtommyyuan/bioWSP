# Final model

`weights.py` contains a deterministic, manually specified linear model. It
returns `W0` with shape (2, 48) and a zero bias with shape (2,). There is no
hidden layer, training, fitted normalization, file access, network access, or
process execution in `build()`. Feature and class positions are found by name.

For each band and mirror pair, let `D_power` be left-minus-right imagery power
and `D_erd` be left-minus-right change from the preceding rest. The right-hand
score is

```
score = -sum(band_weight * pair_weight * (D_power + D_erd) / 2)
logit[right_fist] = score / 2
logit[left_fist]  = -score / 2
```

The hand-written band weights are mu 0.65 and beta 0.35. The pair weights are
FC3/FC4 0.15, C3/C4 0.60, and CP3/CP4 0.25. Thus the model uses 12 asymmetry
features and has 24 nonzero entries in `W0`; all other inputs have zero weight.

Imagined hand movement often suppresses sensorimotor rhythms more strongly
over the opposite hemisphere. A negative left-minus-right asymmetry therefore
supports right-fist imagery. Mu receives greater weight as a prominent motor
imagery rhythm, and C3/C4 receive the most weight because they overlie the
central hand areas. Smaller contributions from neighboring sites and beta
provide complementary evidence. These relative strengths are physiological
heuristics, not estimated effects.

The equal mixture of power and ERD is equivalent to imagery asymmetry minus
half the rest asymmetry. It partially compensates persistent channel and
hemisphere differences while limiting dependence on the short, potentially
noisy two-second baseline. Zero bias preserves symmetry between hands; the
slight training class imbalance is not used for the balanced-accuracy goal.

# Development evaluations

All 10 permitted evaluations were used, each on 720 trials from 16 people.
Every candidate used manually written constants; no optimizer, regression,
gradient updates, or fitting to synthetic inputs was used. Aggregate dev
scores were used to select among these designs. No real trial data were read.

Unless specified otherwise, candidates used the band and spatial weights
above. Clipped candidates bounded each asymmetry at +/-4 dB for mu and +/-3 dB
for beta, using an exact ReLU representation. Power-plus-ERD candidates gave
equal weight to those two sources.

| Call | Design | Balanced accuracy | Accuracy | Left recall | Right recall | AUROC | Predicted right |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Linear ERD only | 0.5570 | 0.5569 | 0.543 | 0.571 | 0.5795 | 51.4% |
| 2 | Clipped ERD only | 0.5501 | 0.5500 | 0.532 | 0.568 | 0.5783 | 51.8% |
| 3 | Clipped imagery power only | 0.5736 | 0.5736 | 0.593 | 0.554 | 0.6070 | 48.1% |
| 4 | Clipped power plus ERD | 0.5737 | 0.5736 | 0.560 | 0.588 | 0.6071 | 51.4% |
| 5 | Clipped power plus ERD, C3/C4 only | 0.5737 | 0.5736 | 0.546 | 0.602 | 0.6031 | 52.8% |
| 6 | Mu-minus-beta power contrast plus ERD | 0.5626 | 0.5625 | 0.510 | 0.616 | 0.5882 | 55.3% |
| 7 | Clipped power plus ERD, mu only | 0.5654 | 0.5653 | 0.532 | 0.599 | 0.6016 | 53.3% |
| 8 | Clipped power plus ERD, beta only | 0.5570 | 0.5569 | 0.554 | 0.560 | 0.5926 | 50.3% |
| 9 | Clipped power plus bounded suppression at individual sites | 0.5653 | 0.5653 | 0.562 | 0.568 | 0.6093 | 50.3% |
| 10 | **Linear power plus ERD; final choice** | **0.5792** | **0.5792** | **0.568** | **0.591** | **0.6044** | **51.1%** |

For call 5 the C3/C4 pair weight was 1. For calls 7 and 8 the sole band weight
was 1. Call 6 assigned half the evidence to `clip(D_mu_power - D_beta_power,
-4, 4)` and half to the usual clipped mu/beta ERD combination. Call 9 assigned
half to clipped imagery asymmetries and half to the left-minus-right difference
of `min(max(-ERD, 0), limit)` at individual electrodes, with limits of 6 dB for
mu and 4 dB for beta. Left-hemisphere suppression supported the right hand.

The final source removes unused clipping code from candidate 10 and adds
comments; its returned arrays and predictions are unchanged. The best dev
balanced accuracy is **57.92%**, compared with a constant predictor's 50%.
These results were used for model selection and are not an independent test
estimate. Unseen-person variation and unremoved artifacts remain limitations;
the linear model does not bound extreme inputs. The hidden test was not scored.

# Verification

`python3 check.py` passed for every evaluated candidate and for the final file.
`python3 run.py verify_model.py` checks the final model using constructed inputs
only: correct contralateral direction, hemisphere symmetry, neutral bilateral
suppression, zero input, deterministic arrays, feature/class order independence,
and finite outputs for extreme inputs. It also checks the final coefficient
formula, to confirm equivalence with evaluated candidate 10 after cleanup.
