# Final model

`weights.py` implements the requested deterministic NumPy `build(features, classes)` function. It returns `W0`, `b`, `W1`, `b1`, and `W2`, with **62 hidden units** and 149 input features. The no-pCR logit is zero; the pCR logit is the response score. All parameters are hand-written constants or algebraic expansions of those constants. The function performs no file access, network access, process execution, training, or optimization.

The selected model is candidate 9, `09_tighter_caps`, with checker-reported SHA-256 prefix **8f13c68af4ef**. Candidate 10 was evaluated and then the exact candidate-9 file was restored.

## What it does and why

The score combines a clinical prior with bounded molecular adjustments:

1. **Receptor subtype and assigned regimen.** A hand-specified table gives approximate response propensities for each arm and receptor subtype. HR-positive/HER2-negative cancers generally receive lower scores. The model favors the subtype/regimen combinations plausibly benefiting from HER2-directed drugs, carboplatin/veliparib, MK-2206, or pembrolizumab. These probabilities are subjective starting values informed by biology and broad regimen results, not estimates computed from the benchmark's patients. ReLU conjunctions encode the table, using the stated eligibility restrictions to reduce the number of units.
2. **Hormone dependence and proliferation.** ER, AR, and a luminal-signaling signature reduce the score. Ki-67, cyclins A2/B1, phospho-histone H3, and activated Aurora kinases increase it, reflecting greater susceptibility of cycling tumors to cytotoxic therapy. Individual proliferation endpoints are capped separately so that one unusually high measurement cannot dominate their combined contribution.
3. **HER2 dependence.** HER2 abundance and two activating phospho-HER2 measurements increase the score in HER2-positive tumors, where the assigned regimens include HER2-directed treatment. The phospho-HER2 endpoints are capped separately. Small adjustments to the categorical HR and HER2 effects (+0.25 and -0.40 respectively) reduce overlap with protein information.
4. **Immune response.** HLA class II, CD3-related measurements, PD-L1, and phospho-STAT1 provide positive evidence. HLA class II and PD-L1 receive extra weight with pembrolizumab. The weights are limited because these are microdissected epithelial lysates, not direct counts of tumor-infiltrating lymphocytes.
5. **Additional pathways.** Small contributions represent apoptosis, replication stress, survival signaling, and bypass signaling. AKT phosphorylation has a positive additional effect with MK-2206, and EGFR/HER2 phosphorylation has a positive additional effect with neratinib. These are mechanistic hypotheses, with smaller effects than the main receptor and proliferation signals.

Each molecular signature averages endpoint values after subtracting the medians supplied in `TASK.md`. Its contribution is multiplied by `clip(signature, -1, 1)`, implemented with two ReLUs. Duplicate antibodies and related endpoints share a coefficient instead of each receiving a full pathway effect. Endpoints imputed at the published medians are neutral; actual imputed values may differ slightly because the table rounds the medians. Unused endpoints have zero weights. The model never treats an unmeasured endpoint as an explicit predictive indicator.

Treatment gates shift both ReLU thresholds by 64 when inactive. This implements the stated conditional effects over the documented protein-value range, including the training upper tail; it is not an exact multiplicative gate for arbitrary unbounded inputs. No array identifier is inferred.

## Development evaluations

Exactly **10 of 10** allowed dev evaluations were used. Each variant was manually specified; the only real-data feedback inspected was the evaluator's aggregate metrics. No patient-level data, predictions, gradients, optimizers, regression, or synthetic-data fitting were used. AUROC determined the final choice; the classification threshold was not calibrated to the dev prevalence.

Metrics below reproduce the evaluator output. Sensitivity and specificity are fractions; the last column is the predicted pCR percentage at score > 0.

| Call | Manually specified variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted pCR |
|---|---|---:|---:|---:|---:|---:|
| 1 | Receptor/subtype and regimen priors only | 0.7364 | 0.6667 | 0.333 | 0.938 | 18.4% |
| 2 | Bounded core proteins, immune signals, and broader pathways | 0.7701 | 0.6939 | 0.576 | 0.790 | 37.4% |
| 3 | Stronger core biomarkers; omit weaker generic pathways | 0.7664 | 0.7075 | 0.652 | 0.753 | 42.9% |
| 4 | Stronger drug-specific signaling, including VC and AMG-386 hypotheses | 0.7645 | 0.6939 | 0.591 | 0.778 | 38.8% |
| 5 | Candidate 2 with reduced categorical/protein receptor overlap | 0.7763 | 0.6803 | 0.576 | 0.765 | 38.8% |
| 6 | Candidate 5 with more immune and less proliferation weight | 0.7744 | 0.7143 | 0.576 | 0.827 | 35.4% |
| 7 | Candidate 5 with separate proliferation/phospho-HER2 caps | 0.7763 | 0.6803 | 0.576 | 0.765 | 38.8% |
| 8 | Candidate 7 without weaker generic pathway hypotheses | 0.7746 | 0.6939 | 0.591 | 0.778 | 38.8% |
| **9** | **Candidate 7 with the upper signature cap reduced from 2 to 1; selected** | **0.7851** | **0.7075** | **0.500** | **0.877** | **29.3%** |
| 10 | Candidate 9 with all molecular coefficients multiplied by 0.75 | 0.7847 | 0.7075 | 0.455 | 0.914 | 25.2% |

The selected model improved dev AUROC by **0.0487** over the clinical-only baseline. Its thresholded results correspond to 33 true positives, 10 false positives, 71 true negatives, and 33 false negatives among 147 patients. The final two candidates were nearly tied on AUROC; this small difference is not evidence of a reliable generalization advantage. Repeated model selection on this small dev set can make its best score optimistic. Hidden-test performance is unknown.

The score predicts outcome under the patient's assigned regimen. Arm effects incorporate this trial context and are not causal treatment comparisons. The hand-set logits are ranking scores, not validated response probabilities.

## Validation

- `python3 check.py` passed for the restored final file: `W0 (2, 149)`, `W1 (62, 149)`, `b1 (62,)`, `W2 (2, 62)`, and finite arrays.
- `python3 run.py validate_model.py` passed on all 24 eligible arm/subtype profiles and 504 constructed inputs. It checked the compiled network against the intended bounded-signature equation, neutrality at the supplied medians, saturation of extreme values, the ER/Ki-67/HER2 directions, the different AKT effects with and without MK-2206, feature/class reordering, and deterministic builds. These inputs were used only to verify behavior, never to adjust or fit parameters.
