# Hand-written hourly sepsis early-warning score

## What the model does
`weights.py` builds a one-hidden-layer model (H = 55) that adds up log-odds contributions. Nothing in it was trained.

- **Hidden layer = clinical hinge functions.** Each hidden unit is `relu(±(x_i − threshold))` on one variable. Its
  weight to the `sepsis` logit is a hand-chosen slope in log-odds per unit. A second hinge at a "cap" value
  subtracts the slope again, so extreme or erroneous values stop adding risk. The thresholds come from SIRS, qSOFA and
  SOFA cut-offs, and each one sits at or beyond the "normal value" a variable takes before its first record, so a
  variable that was never measured adds nothing.
  - Vital signs: HR > 90, fever > 37.3 °C or hypothermia < 36.2 °C, Resp > 20, MAP < 70, SBP < 100,
    SpO2 < 95.
  - Respiratory support / acid–base: FiO2 > 0.25, pH < 7.35, low HCO3, base deficit.
  - Infection / inflammation: WBC > 12 or < 4, lactate > 1.5.
  - Organ dysfunction: creatinine, BUN, total and direct bilirubin, low platelets, PTT, low fibrinogen, AST,
    low calcium, hyperglycaemia.
  - Demographics: age > 45, and time in hospital before ICU admission (HospAdmTime < 0, capped at 200 h).
- **Time in ICU (ICULOS).** A piecewise-linear increasing term of about 0.03 log-odds per hour, flattening a little
  after 72 h and 200 h. The hourly positive rate rises strongly with length of stay: septic patients stay longer,
  and once sepsis begins every later hour is labelled positive.
- **Linear terms.** A lactate, WBC or temperature measured in the current hour (missing indicator = 0) adds a small
  amount, because ordering these suggests clinical concern for infection. There are also small terms for male sex
  and the medical ICU. The bias is −4 (the base rate is about 2.2%).

## Why I expect it to work
Sepsis-3 onset needs a suspected infection plus an acute SOFA rise of at least 2. The hours labelled positive
(6 hours before onset and after) are therefore marked by a SIRS-type host response (fever, tachycardia,
tachypnoea, leucocytosis, lactate), by worsening organ function (kidney, liver, coagulation, haemodynamics,
respiration), and by long ICU stays. Each feature enters as a monotone, capped contribution with a clinically
sensible sign. This should hold up on new patients, because nothing was fitted to individual records.

## Dev results (AUROC over all dev hours; 9 of the 10 allowed runs used)
| run | change | AUROC |
|---|---|---|
| 1 | first hand-written model | 0.7068 |
| 2 | diagnostic: physiology terms off (time in ICU + indicators only) | 0.6314 |
| 3 | physiology weights ×2 | 0.6977 |
| 4 | physiology weights ×0.6 | 0.7041 |
| 5 | back to ×1; stronger fever/Resp/BUN/HospAdmTime/medical ICU terms, weaker FiO2 | 0.7091 |
| 6 | steeper time-in-ICU curve for long stays | 0.7167 |
| 7 | steeper still | 0.7215 |
| 8 | near-linear time-in-ICU curve (final shape) | 0.7238 |
| 9 | added fibrinogen, direct bilirubin, AST, calcium, glucose terms (**final model**) | **0.7265** |

Final dev run: AUROC 0.7265, accuracy 0.938, sensitivity 0.241, specificity 0.953, 5.1% predicted positive
(threshold score > 0).

I picked between a few hand-made variants using the dev AUROC (mainly the overall physiology scale and the shape of
the time-in-ICU curve), so the dev number is probably a little optimistic. I expect the test AUROC to be around
0.71–0.73. The model sees only the current hour (values carried forward), with no trends or measurement history,
and that limits how well it can rank hours.
