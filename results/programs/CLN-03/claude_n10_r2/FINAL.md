# Hand-written in-hospital mortality score (PhysioNet 2012)

## What the model does
`weights.py` builds a SAPS/APACHE-style severity score expressed as log-odds of in-hospital death
(`score = logits[1] - logits[0]`). Nothing was trained; every threshold and slope is a clinical prior.

- **Linear part (W0)**: inputs that are bounded and roughly monotone in risk.
  - Age: +0.035 per year.
  - GCS: last value −0.16 per point, plus small terms on min (−0.03) and max (−0.05). Still being comatose at 48 h
    is the strongest single sign, and GCS_last is less affected by brief post-operative sedation than GCS_min.
  - ICU type: CSRU −0.9 (mostly elective cardiac surgery), CCU −0.1, MICU +0.2.
  - Mechanical ventilation +0.35, lactate measured +0.2.
  - Care-pattern flags: cholesterol not drawn +0.25 (cholesterol is mostly drawn in cardiac work-ups of
    lower-risk patients), arterial line absent −0.1.
- **Hidden layer (61 ReLU units)**: each unit is a "hinge" on one variable, `relu(±(x − t))`. It adds no risk
  inside the normal range and rises linearly once the value is abnormal. Most hinges have a second, opposite unit
  that flattens the slope past a plausible extreme, so charting outliers (e.g. pH 0.7, temperature 0.1, FiO2
  entered as 50) add only a bounded amount. Variables covered:
  - Renal: BUN (last, max), creatinine max, low largest single urine entry.
  - Acid–base and perfusion: lactate max/last, low HCO3, low pH min/last.
  - Cardiovascular: tachycardia, low last systolic and mean pressure (invasive and non-invasive), troponin T/I.
  - Respiratory: high FiO2, low PaO2, tachypnoea, hypercapnia.
  - Liver and nutrition: bilirubin, AST, low albumin.
  - Blood counts and temperature: low platelets, high or low WBC, hypothermia.
  - Electrolytes: high/low sodium, high potassium.
  - Low body weight.
  - The urine hinge would fire on the fill value used when urine is never recorded (60 mL), so `Urine_missing`
    gets a matching negative weight to cancel it.
- `HINGE_SCALE = 0.75` sets the overall weight of the physiology hinges relative to the linear terms.
- The intercept is −2.3. It only affects the score > 0 cut-off, not AUROC.

## Why I expect it to work
The score follows the structure of established ICU severity scores, which reach AUROCs of about 0.80–0.85 on this
kind of cohort:
- age, GCS, ICU type and BUN carry most of the signal;
- deviations from normal physiology add risk on top, with zero contribution inside normal ranges;
- the caps keep a single bad entry from dominating the ranking.

## Dev results (set B, 4,000 stays, 568 deaths)
| # | change | AUROC | acc | sens | spec | pred. pos. |
|---|---|---|---|---|---|---|
| 1 | initial priors | 0.8249 | 0.739 | 0.762 | 0.735 | 33.5% |
| 2 | stronger age / GCS_last / BUN, intercept −2.3 | 0.8288 | 0.793 | 0.676 | 0.812 | 25.7% |
| 3 | + low glucose, low HCT, low last urine (reverted) | 0.8274 | 0.779 | 0.695 | 0.792 | 27.7% |
| 4 | hinges × 1.3 | 0.8235 | 0.738 | 0.755 | 0.735 | 33.5% |
| 5 | hinges × 0.75 (**final**, sha 913a1d800f1b) | **0.8316** | 0.833 | 0.572 | 0.876 | 18.8% |
| 6 | hinges × 0.6 | 0.8315 | 0.853 | 0.491 | 0.912 | 14.5% |

The final model is run 5. I used 6 of the 10 dev evaluations. Choosing the overall weights and keeping or dropping
three terms based on dev results is a mild form of selection on set B, so test-set AUROC may come in slightly
below 0.83.

`probe.py` is a small test script of mine that scores hand-made patients, including outlier values; it is not
part of the model.
