# Hand-written model: liver stiffness >= 8 kPa from routine NHANES measurements

## What the model does
`weights.py` builds a hand-set additive risk score. It is a logit for P(LSM >= 8 kPa), with
`logits[0] = 0` and `logits[1] = score`. No weight was fitted. The hidden layer (H = 58 ReLU units, each
reading one input) only builds piecewise-linear transforms of single inputs: logarithms of the enzymes,
caps on extreme values and thresholds. So the model is a generalized additive model with these terms. Each term
is centred on a typical U.S. adult, and the intercept is about -2.3 (about 10% baseline prevalence).

| Domain | Term (coefficient on the logit) | Rationale |
|---|---|---|
| Hepatocellular injury | +1.2·ln(AST), capped at 250 U/L | AST is the strongest blood marker of fibrosis (FIB-4, APRI) |
| | +0.25·ln(ALT), capped at 200 | NAFLD activity; kept small because a high AST/ALT ratio points to fibrosis |
| Cholestasis / alcohol / NAFLD | +0.55·ln(GGT), +0.35·ln(ALP) | GGT is a strong correlate of liver stiffness |
| Portal hypertension | −0.004·platelets, plus −0.012 per 10³/µL below 160 | thrombocytopenia in advanced fibrosis |
| Synthetic function | −0.8·albumin (2.5–4.8), +0.25·globulin, +0.25·ln(bilirubin) | parts of cirrhosis scores (NFS, Child-Pugh) |
| Metabolic / steatosis | +0.07·BMI (18–60), +0.035·waist cm (70–150) | obesity is the main driver of high LSM in NHANES (NAFLD; also affects how the probe measures) |
| | diabetes +0.75, borderline +0.3, +0.28·HbA1c (5–10.5 %) | type 2 diabetes roughly doubles the odds of advanced fibrosis |
| | +0.2·ln(triglycerides), +0.05·uric acid | markers of metabolic syndrome |
| Other | +0.012·age, +0.3 male | fibrosis builds up with age and is more common in men |
| | +0.12·RDW (11.5–20), +0.2·creatinine (0.6–6) | heart failure / liver congestion and chronic kidney disease raise LSM |

Missing measurements already hold healthy values, so they contribute about zero. The missing indicators are not used.

## Why I expect it to work
LSM >= 8 kPa in a general population sample is driven mostly by metabolic liver disease (obesity, diabetes) and,
less often, by injury-driven fibrosis (high AST/GGT, low platelets and albumin). The score combines the
inputs of established non-invasive fibrosis scores (FIB-4, NAFLD fibrosis score) with the metabolic factors that
are known to dominate VCTE stiffness. The log transforms and caps keep a few extreme lab values from swamping
the ranking. I checked the score on inputs I constructed (`test_model.py`, run via `run.py`). Healthy adult:
−3.1. Obese diabetic: −0.1. Obese with high enzymes: −0.1. Cirrhosis-like labs: +0.5.

## Dev results (1,431 participants, 143 positive)
| Run | Change | AUROC | Acc | Sens | Spec | Pred. pos |
|---|---|---|---|---|---|---|
| 1 | initial model (BMI 0.055, waist 0.028) | 0.8285 | 0.881 | 0.413 | 0.933 | 10.1% |
| 2 | stronger obesity terms (BMI 0.07, waist 0.035), **final** | 0.8296 | 0.876 | 0.476 | 0.921 | 11.9% |

The difference between the two runs is within noise for 143 positives. I kept the second version because it fits
the published evidence that obesity dominates LSM in NHANES. I then stopped, after 2 of the 10 dev evaluations,
so that the model would not be tuned to the dev set.
