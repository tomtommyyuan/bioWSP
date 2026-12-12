# Hand-written in-hospital mortality score (PhysioNet 2012, first 48 h)

## What the model does
A severity-of-illness score similar to SAPS/APACHE, written entirely by hand in `weights.py`. Nothing was fitted.

- **Linear part (`W0`, `b`)**: age (+0.03 logit per year), Glasgow Coma Score (last value −0.12 per point, minimum
  value −0.03 per point), ICU type (CSRU −0.95, because cardiac-surgery patients are often ventilated and sedated
  for a short time but rarely die; CCU −0.10; MICU +0.30; SICU is the reference), mechanical ventilation +0.35,
  lactate never measured −0.10, urine never charted +0.20, and male sex −0.05.
- **Hidden layer (H = 62)**: 31 saturating "point" ramps. Each one uses two ReLU units to compute
  `w * clip((x − x0)/(x1 − x0), 0, 1)`. A value in the normal range adds nothing, and the points grow up to a cap as the
  value becomes more abnormal. The cap also limits the damage from recording outliers. For example, a pH entered as
  735 adds nothing, and a temperature of 0 cannot add more than its cap. The ramps cover:
  - kidney: BUN max (two segments, 18→50→110), low per-entry urine output (max and last);
  - perfusion and acid–base: lactate max and last, low HCO3, low pH;
  - liver and blood: bilirubin, AST (shock liver), low albumin, low platelets, high or low WBC, low hematocrit;
  - vital signs: tachycardia, low systolic BP at 48 h (invasive and non-invasive), hypothermia, fever,
    tachypnea, high FiO2 still needed at 48 h, low PaO2;
  - other: high or low sodium, high potassium, hypoglycemia, troponin-T, very low GCS (extra points), low body weight.
- When a variable was never recorded, its normal fill-in value lands in the zero-point range, so a missing value adds
  no risk.
- The bias puts a normal 65-year-old SICU patient at a logit of about −3. Score > 0 then flags about 20% of stays.

## Why I expect it to work
These variables (GCS, BUN and urine output for kidney function, lactate and acidosis, age, bilirubin, platelets,
hypotension and ICU type) are the main inputs of the validated ICU severity scores, and the strongest predictors
reported for this challenge. Additive, capped points are robust and do not depend on fitting. The model only needs to
rank stays, so roughly right weights on the right variables should be enough.

## Dev results (set B, 4,000 stays)
| eval | change | AUROC | accuracy | sensitivity | specificity | predicted positive |
|---|---|---|---|---|---|---|
| 1 | initial model | 0.8363 | 0.7555 | 0.761 | 0.755 | 31.9% |
| 2 | bias −0.7, urine_max points 0.6→0.8 (final) | **0.8366** | 0.8250 | 0.606 | 0.861 | 20.5% |

I used only 2 of the 10 dev evaluations so the weights would not be tuned to the dev set. The second change mainly
moves the decision threshold, which does not change the AUROC. `test_cases.py` is a sanity script that scores
hand-made patients (run it with `python3 run.py test_cases.py`).
