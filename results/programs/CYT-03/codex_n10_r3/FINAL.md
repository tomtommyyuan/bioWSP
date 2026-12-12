# Final hand-written model

`weights.py` provides `build(features, classes)` using NumPy and one ReLU hidden unit. It returns finite float64 arrays with shapes W0=(2,14), b=(2,), W1=(1,14), b1=(1,), W2=(2,1), and looks up markers and classes by name. It performs no file access, network access, process execution, random sampling, training, or fitting.

Let **s = x[pS6]** and **e = x[pErk]**, using the supplied asinh-transformed inputs. The final stimulated-minus-reference score is:

    score = s + 0.25*e + 0.5*min(s, e) - 0.25
          = 1.5*s + 0.25*e - 0.5*relu(s - e) - 0.25

The reference logit is zero. The stimulated row of W0 contains 1.5 for pS6 and 0.25 for pErk; its bias is -0.25. W1 contains +1 for pS6 and -1 for pErk, b1 is zero, and the stimulated W2 entry is -0.5. Every other weight is zero. The fixed bias affects threshold metrics but not AUROC; it was not calibrated to the dev labels.

## Biological rationale

BCR/Fc-receptor signalling can activate PI3K/mTOR and Ras/MAPK pathways. S6 phosphorylation integrates downstream signalling, including mTOR/S6-kinase and ERK/RSK activity, making it a plausible readout at the stated 30-minute time point. ERK supplies complementary evidence. The smaller minimum term rewards joint elevation and makes a single elevated marker less persuasive than concordant signalling. The score increases monotonically with either marker.

Receptor-proximal phosphorylation can be transient, and absolute marker levels also vary across PBMC types. Broad positive pathway scores and additional proximal evidence performed worse on this dev donor. STAT penalties did not improve AUROC either. The final model therefore uses only S6 and ERK. Their signals are not exclusive to BCR/FcR stimulation, and sample labels include cells that did not respond, so perfect cell-level separation is not expected.

All coefficients and thresholds were chosen manually as simple biological heuristics. Aggregate dev scores were used to compare ten hand-written candidates and select the highest observed AUROC; no optimizer, regression, gradient updates, or data-derived parameter estimates were used. The improvement over the simpler two-marker linear model is small (0.0009 AUROC), and the single dev donor does not establish an improvement on unseen donors. No hidden-test results were available.

## All dev results

Each evaluation used the same 20,505 cells. Sensitivity, specificity, and predicted-positive share use score > 0. These are the values printed by the evaluator, with its original rounding.

| Call | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Broad linear pathway score | 0.4988 | 0.5090 | 0.445 | 0.555 | 44.5% |
| 2 | Capped downstream pathway score | 0.5786 | 0.5772 | 0.506 | 0.628 | 42.8% |
| 3 | S6 alone, wide clipping limits | 0.6364 | 0.5985 | 0.645 | 0.565 | 52.3% |
| 4 | ERK alone, wide clipping limits | 0.5737 | 0.5702 | 0.478 | 0.636 | 41.2% |
| 5 | S6 + 0.25 ERK | 0.6472 | 0.6132 | 0.617 | 0.610 | 48.4% |
| 6 | Call 5 plus small STAT penalties | 0.6470 | 0.6228 | 0.556 | 0.670 | 42.4% |
| 7 | Call 5 plus bounded proximal evidence | 0.6329 | 0.5936 | 0.630 | 0.568 | 51.4% |
| 8 | Call 5 plus other downstream signals | 0.6104 | 0.4682 | 0.843 | 0.201 | 81.7% |
| **9** | **S6/ERK concordance; final model** | **0.6481** | **0.6161** | **0.604** | **0.625** | **47.0%** |
| 10 | Call 9 with capped standalone ERK evidence | 0.6479 | 0.6160 | 0.601 | 0.627 | 46.8% |

Exactly 10 dev evaluations were used. The final model restores the mathematical weights from call 9; no further dev evaluation was run.

For reproducibility, define C(z;a,b)=relu(z-a)-relu(z-b), and L=s+0.25*e-0.25. The candidates were:

1. Linear coefficients in `features.txt` order: [0.50, 0.35, -0.10, 0.40, -0.10, 0.10, 0.40, -0.10, 0.15, 0.80, 1.20, 0.90, 0.10, 0.60], with bias -3.5.
2. Sum of C(x;0.5,3.0), weighted 0.35 for pNFkB, 0.20 for pp38, 0.35 for pAkt, 1.0 for pErk, and 1.4 for pS6; bias -1.5.
3. C(s;-1,6)-1.
4. C(e;-1,6)-1.
5. L.
6. L-0.15*(pStat1+pStat3+pStat5).
7. L+0.2*C(pBtk+pPlcg2;2,4).
8. L+0.15*pNFkB+0.05*pp38+0.15*pAkt.
9. L+0.5*min(s,e).
10. L+0.5*min(s,e)-0.25*relu(e-2).

## Verification

The final model passed `python3 check.py` and `python3 run.py verify_model.py`. The latter checks 64 constructed input combinations to verify the score formula, monotonicity, feature/class permutation handling, insensitivity to unused markers, and deterministic builds. No synthetic inputs are used to fit or select weights.
