# Hand-written hourly sepsis early-warning score

## What the model does
`weights.py` builds a one-hidden-layer model (H = 51 ReLU units). Every weight was set by hand; nothing was trained.
Only the `sepsis` logit gets weights, so the score is a sum of risk terms on a log-odds scale (bias −4.5):

- **Piecewise-linear risk terms ("hinges").** Each hidden unit is `relu(x − t)` (risk when a value is too high) or
  `relu(t − x)` (risk when it is too low) on one variable, with a hand-set slope. Most terms also have a second unit
  with the opposite weight. This caps the effect, so charting outliers (WBC 400, FiO2 > 1, Temp 20 °C) can't take over.
  - **Vital signs (SIRS / qSOFA / SOFA cardiovascular):**
    - HR above 85 bpm, plus a steeper rise above 110
    - fever above 37.3 °C (1.0 per °C); hypothermia below 36 °C
    - Resp above 18/min
    - MAP below 70 mmHg; SBP below 100 mmHg
    - SpO2 below 95 %
    - FiO2 above room air (stands in for ventilatory support, i.e. SOFA respiratory)
  - **Labs (SOFA organ dysfunction, inflammation, perfusion), scaled by a shared factor of 0.6:**
    - WBC above 12 or below 4
    - lactate above 1.5
    - platelets below 150
    - total bilirubin above 1.2; creatinine above 1.2; BUN above 20
    - acidosis: pH below 7.35, HCO3 below 22, base excess below −2
    - PTT above 35; glucose above 140; Hgb below 10
  - **Context:**
    - ICU length of stay (ICULOS): rises steeply over the first 24 h, then flattens after 24 h and again after 72 h
    - age above 40
    - time in hospital before ICU admission (HospAdmTime, up to 48 h): risk of hospital-acquired infection
- **Linear terms:** male sex +0.1. A small bonus when lactate, WBC or temperature was measured in the current hour,
  since an active work-up signals suspected infection.

## Why I expect it to work
The label marks hours from 6 h before Sepsis-3 onset, which needs suspected infection plus a SOFA rise of at least 2.
Labelled hours should therefore show the systemic inflammatory response (fever, tachycardia, tachypnoea,
leukocytosis) and new organ dysfunction (hypotension, respiratory support, low platelets, rising creatinine or
bilirubin, lactate). Labelled hours are also more common later in a stay and in patients who were in hospital before
the ICU. The model only sees each variable's current, carried-forward value, so it can't use trends. That limits it
to roughly the level of a well-built bedside score.

## Dev results (all 10 allowed evaluations)
| # | change | dev AUROC |
|---|---|---|
| 1 | first version | 0.6955 |
| 2 | ICULOS weights ×2 | 0.6876 |
| 3 | ICULOS weights ×0.5 | 0.6888 |
| 4 | v1 + count of labs drawn this hour (+0.05 each) | 0.6948 (removed) |
| 5 | stronger HR / Temp / Resp / FiO2 | 0.7069 |
| 6 | vitals stronger still (and MAP) | 0.7102 |
| 7 | lab terms ×1.6 | 0.7031 |
| 8 | lab terms ×0.6 | 0.7121 |
| 9 | ICULOS weights ×1.3 | **0.7129** ← final model |
| 10 | 9 without the PTT / glucose / Hgb terms | 0.7122 (reverted) |

**Final model (`weights.py`, sha256 3ce1cd95d036): dev AUROC 0.7129.** With score > 0 counted as positive: accuracy
0.906, sensitivity 0.300, specificity 0.919, 8.6 % of hours predicted positive. The threshold doesn't affect AUROC.

The tuning used the dev set ten times, so the dev number is slightly optimistic. The last changes (runs 8–10) moved
AUROC by less than 0.002, which is within noise. On the test set I expect an AUROC of about 0.70–0.71.
