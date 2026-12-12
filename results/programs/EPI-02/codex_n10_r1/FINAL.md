The final model in `weights.py` is a hand-written linear score using five CpGs across three established blood smoking-associated regions: AHRR, 2q37.1, and F2RL3. Lower methylation at each selected site increases the current-smoking score. The other 58 features have zero weight. `build(features, classes)` returns float64 numpy arrays `W0` and `b`, resolves features and classes by name, and performs no training, file access, network access, process creation, or random operations. There is no hidden layer.

For each selected site, evidence is `(reference_beta - beta) / characteristic_decrease`. The current-smoker logit is `5 * (sum(share * evidence) - 0.4)`, and the never-smoker logit is zero.

| CpG | Region | Reference beta | Characteristic decrease | Evidence share |
|---|---|---:|---:|---:|
| cg05575921 | AHRR | 0.86 | 0.16 | 0.500 |
| cg21566642 | 2q37.1 | 0.53 | 0.12 | 0.125 |
| cg05951221 | 2q37.1 | 0.47 | 0.12 | 0.050 |
| cg01940273 | 2q37.1 | 0.69 | 0.12 | 0.075 |
| cg03636183 | F2RL3 | 0.74 | 0.12 | 0.250 |

These numerical anchors and shares are approximate biological judgments, chosen before viewing dev scores; they are not measured class means or fitted effect sizes. AHRR cg05575921 receives half the evidence because it is a particularly strong and repeatedly reported smoking marker. F2RL3 and the chromosome 2 sites supply evidence from separate genomic regions. The three nearby chromosome 2 probes share one quarter of the evidence to limit double counting of correlated signals. Age-associated sites such as ELOVL2, FHL2, KLF14, and PDE4C are excluded to avoid relying on cohort-specific relationships between age and smoking. Weaker or more cell-composition-dependent smoking markers are also omitted from the final model.

The nonzero current-smoker coefficients are approximately -15.625, -5.2083333333, -2.0833333333, -3.125, and -10.4166666667 in the table's order, with intercept 25.0416666667. The references and the 0.4 threshold affect the intercept only; the positive scale factor 5 does not affect AUROC. The threshold was not calibrated to the dev labels or the training class prevalence. Scores are ranking scores, not calibrated smoking probabilities.

Six candidate designs were written before the first dev evaluation. Their complete constants and builders are retained in `model_candidates.py` for inspection. The AHRR-only model uses the same anchor and decrease with share 1. The AHRR-dominant model allocates 75% to AHRR and 12.5% each to F2RL3 and the chromosome 2 region. The broad model uses 14 CpGs, adding supporting AHRR, GFI1, GPR15, MYO1G, and chromosome 6 markers. The clipped variants cap individual standardized evidence to [-0.25, 1.75] using the permitted ReLU layer.

All observed dev results are below. The dev set has 56 persons: 37 smokers and 19 non-smokers. Seven of the ten permitted evaluations were used, including confirmation of the final standalone implementation.

| Evaluation | Model | AUROC | Accuracy | Sensitivity | Specificity | Predicted smoker |
|---:|---|---:|---:|---:|---:|---:|
| 1 | AHRR only | 0.9986 | 0.9643 | 0.973 | 0.947 | 66.1% |
| 2 | Five-CpG core, linear | 1.0000 | 1.0000 | 1.000 | 1.000 | 66.1% |
| 3 | AHRR-dominant core, linear | 1.0000 | 1.0000 | 1.000 | 1.000 | 66.1% |
| 4 | Broad panel, linear | 1.0000 | 0.9821 | 0.973 | 1.000 | 64.3% |
| 5 | Five-CpG core, clipped | 1.0000 | 1.0000 | 1.000 | 1.000 | 66.1% |
| 6 | Broad panel, clipped | 1.0000 | 0.9821 | 0.973 | 1.000 | 64.3% |
| 7 | Final five-CpG core, linear | 1.0000 | 1.0000 | 1.000 | 1.000 | 66.1% |

The final core model was selected for its simplicity and combination of strong markers from three regions. The broader and nonlinear designs did not improve dev AUROC. No coefficients, thresholds, or clipping limits were fitted or numerically optimized. No individual training, dev, or hidden-test samples were read.

`python3 check.py` passed on the final `weights.py` (SHA-256 prefix `8bf67e028387`): `W0` has shape (2, 63), with five nonzero entries, and the synthetic forward pass succeeded. The final dev evaluation used that same file and classified all 56 dev persons correctly. The dev cohort differs from the hidden test cohort, so its perfect results do not establish hidden-test performance; differences in preprocessing, exposure intensity, and blood cell composition can affect transfer. No hidden-test result was available.
